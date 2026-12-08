"""Cooperatively restore originally-correct helpers after a focus route.

This focused search reuses two saved Enterprise macros. It searches legal
support moves of helpers that were already misplaced at the warm start, then
tries to return the helper that was correctly placed before the macro to any
empty compatible Target. A candidate is promoted only for a verified net gain.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
ESA_DIR = ROOT / "SpOC3-main" / "Challenge 3 Programmable Cubes"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ESA_DIR))

import occupied_target_chain_planner as replay_tools  # noqa: E402
import scaffold_mobility_search as scaffold  # noqa: E402
import two_scaffold_route_search as routes  # noqa: E402
from programmable_cubes_UDP import ProgrammableCubes, programmable_cubes_UDP  # noqa: E402
from search_deadline import SearchDeadline  # noqa: E402


def _key(sim: ProgrammableCubes) -> bytes:
    return np.asarray(sim.cube_position, dtype=np.int16).tobytes()


def _count(sim: ProgrammableCubes, types: np.ndarray,
           target_sets: list[set[tuple[int,int,int]]]) -> int:
    return int(replay_tools.exact_matches(np.asarray(sim.cube_position), types, target_sets))


def _empty_goals(sim: ProgrammableCubes, cube: int, types: np.ndarray,
                 targets: np.ndarray, target_types: np.ndarray) -> set[tuple[int,int,int]]:
    occupied = {tuple(map(int, p)) for p in sim.cube_position}
    typ = int(types[cube])
    return {tuple(map(int,p)) for p,t in zip(targets,target_types)
            if int(t)==typ and tuple(map(int,p)) not in occupied}


def _support_pool(sim: ProgrammableCubes, restore_cube: int, focus: int,
                  goals: set[tuple[int,int,int]], baseline_positions: np.ndarray,
                  types: np.ndarray, target_sets: list[set[tuple[int,int,int]]],
                  cap: int) -> list[int]:
    anchors = [tuple(map(int, sim.cube_position[restore_cube])),
               tuple(map(int, sim.cube_position[focus]))]
    anchors.extend(sorted(goals)[:4])
    immediate = set(map(int, np.asarray(sim.cube_neighbours[restore_cube]).tolist()))
    immediate.update(map(int, np.asarray(sim.cube_surroundings[restore_cube]).tolist()))
    ranked = []
    for cube, pos in enumerate(sim.cube_position):
        if cube in (restore_cube, focus):
            continue
        if cube not in immediate:
            distance = min(sum(abs(int(a)-b) for a,b in zip(pos, anchor)) for anchor in anchors)
            if distance > 3:
                continue
        else:
            distance = 0
        was_wrong = tuple(map(int, baseline_positions[cube])) not in target_sets[int(types[cube])]
        ranked.append((0 if was_wrong else 1, distance, cube))
    ranked.sort()
    return [int(cube) for _,_,cube in ranked[:cap]]


def _verify_and_save(source_moves: list[tuple[int,int]], extra: list[tuple[int,int]],
                     initial: np.ndarray, saved_final: np.ndarray, expected_count: int,
                     types: np.ndarray, target_sets: list[set[tuple[int,int,int]]],
                     command_limit: int, udp: Any, deadline: SearchDeadline,
                     output_dir: Path, focus: int, restored_cube: int,
                     support_path: list[tuple[int,int]]) -> tuple[dict[str,Any] | None,str]:
    all_moves = source_moves + extra
    if len(all_moves) > command_limit:
        return None, "command_limit"
    sim = ProgrammableCubes(initial.copy())
    for step, (cube,move) in enumerate(all_moves):
        if step%128==0 and deadline.expired:
            return None,"deadline_during_replay"
        if int(sim.apply_single_update_step(cube,move,step=step))!=1:
            return None,f"replay_rejected_{step}"
    positions=np.asarray(sim.cube_position,dtype=np.int64)
    if not np.array_equal(positions,saved_final):
        return None,"final_state_mismatch"
    count=_count(sim,types,target_sets)
    if count!=expected_count:
        return None,"placement_count_mismatch"
    fitness=float(np.asarray(udp.fitness(replay_tools.make_chromosome(all_moves))).reshape(-1)[0])
    if not np.array_equal(positions,np.asarray(udp.final_cube_positions,dtype=np.int64)):
        return None,"udp_positions_mismatch"
    if deadline.expired:
        return None,"deadline_during_fitness"
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path=output_dir/f"enterprise_cooperative_restore_{stamp}.json"
    payload={"algorithm":"cooperative support moves then restore helper",
             "scenario":"Enterprise","correct_cubes":count,
             "incorrect_cubes":len(types)-count,
             "all_positions_and_types_match_target":count==len(types),
             "commands":len(all_moves),"official_command_limit":command_limit,
             "fitness":fitness,"chromosome":replay_tools.make_chromosome(all_moves).tolist(),
             "final_positions":positions.tolist(),"replay_status":"PASS",
             "independent_replay":True,"accepted_commands":len(all_moves),
             "saved_positions_match":True,"udp_positions_match":True,
             "fitness_matches_udp":True,"focus_cube":focus,
             "restored_previously_correct_helper":restored_cube,
             "support_path":[list(x) for x in support_path]}
    with path.open("x",encoding="utf-8") as f: json.dump(payload,f,ensure_ascii=False,separators=(",",":"))
    return {"path":str(path),"placements":count,"commands":len(all_moves),"fitness":fitness},"PASS"


def run(source_path:Path, route_summary:Path, output_root:Path,
        time_limit:float, support_cap:int, beam_width:int,
        route_seconds:float, route_nodes:int, route_depth:int)->dict[str,Any]:
    deadline=SearchDeadline(time_limit)
    cwd=Path.cwd()
    source_path=(source_path if source_path.is_absolute() else cwd/source_path).resolve()
    route_summary=(route_summary if route_summary.is_absolute() else cwd/route_summary).resolve()
    output_root=(output_root if output_root.is_absolute() else cwd/output_root).resolve()
    output_dir=output_root/"Enterprise"
    output_dir.mkdir(parents=True,exist_ok=True)
    source_doc=json.loads(source_path.read_text(encoding="utf-8"))
    source=source_doc.get("best_verified_official_result",source_doc.get("best",source_doc))
    proposal=json.loads(route_summary.read_text(encoding="utf-8"))
    if Path(str(proposal.get("start_result",""))).resolve()!=source_path:
        raise ValueError("Route proposals do not use the exact source result")
    os.chdir(ESA_DIR)
    udp=programmable_cubes_UDP("Enterprise")
    data=Path(udp.setup["path"])
    initial=np.asarray(np.load(data/"Initial_Config.npy"),dtype=np.int64)
    types=np.asarray(np.load(data/"Initial_Cube_Types.npy"),dtype=np.int64)
    targets=np.asarray(np.load(data/"Target_Config.npy"),dtype=np.int64)
    target_types=np.asarray(np.load(data/"Target_Cube_Types.npy"),dtype=np.int64)
    command_limit=int(udp.setup["max_cmds"])
    source_moves=replay_tools.parse_chromosome(source["chromosome"],command_limit)
    base=ProgrammableCubes(initial.copy())
    replayed=0
    for i,(cube,move) in enumerate(source_moves):
        if i%128==0 and deadline.expired:
            break
        if int(base.apply_single_update_step(cube,move,step=i))!=1:
            raise ValueError(f"warm-start replay rejected command {i}")
        replayed+=1
    if deadline.expired:
        stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        partial={"algorithm":"cooperative support moves then restore helper",
                 "scenario":"Enterprise","source_result":str(source_path),
                 "status":"TIME_LIMIT_DURING_WARM_START_REPLAY",
                 "warm_start_commands":len(source_moves),"warm_start_commands_replayed":replayed,
                 "elapsed_seconds":deadline.wall_elapsed_seconds,
                 "monotonic_elapsed_seconds":deadline.monotonic_elapsed_seconds,
                 "time_limit_seconds":time_limit}
        path=output_dir/f"cooperative_restore_partial_{stamp}.json"
        with path.open("x",encoding="utf-8") as f: json.dump(partial,f,indent=2)
        print(json.dumps({**partial,"summary_file":str(path)},indent=2))
        return partial
    baseline_positions=np.asarray(base.cube_position,dtype=np.int64)
    if not np.array_equal(baseline_positions,np.asarray(source["final_positions"],dtype=np.int64)):
        raise ValueError("warm-start replay did not match saved positions")
    targets_by_type=replay_tools.make_target_sets(targets,target_types,int(max(types.max(),target_types.max()))+1)
    baseline_count=_count(base,types,targets_by_type)
    baseline_wrong_ids={i for i,pos in enumerate(baseline_positions)
                        if tuple(map(int,pos)) not in targets_by_type[int(types[i])]}
    route_rows=[r for r in proposal.get("tests",[]) if r.get("focus_route") and r.get("net_gain")==0]
    stats={"macros":0,"previously_correct_helpers":0,"support_proposals":0,
           "legal_support_moves":0,"rejected_support_moves":0,"unique_support_states":0,
           "restoration_routes_tested":0,"restoration_routes_found":0,
           "verified_net_gains":0}
    records=[]; best=None
    verification_reserve=max(5.0,min(18.0,time_limit*0.2))
    for row in route_rows:
        if deadline.expired or deadline.remaining_seconds<=verification_reserve+3: break
        focus=int(row["focus"])
        prefix=[tuple(map(int,x)) for x in row["prefix"]]
        helper_path=[tuple(map(int,x)) for x in row["helper_path"]]
        focus_route=[tuple(map(int,x)) for x in row["focus_route"]]
        focus_macro=prefix+helper_path+focus_route
        state=scaffold._clone_simulator(base,deadline)
        if state is None: break
        if any(not routes._reason(state,c,m)[0] or int(state.apply_single_update_step(c,m))!=1
               for c,m in focus_macro):
            records.append({"focus":focus,"status":"saved_macro_replay_failed"}); continue
        if tuple(map(int,state.cube_position[focus])) not in targets_by_type[int(types[focus])]:
            records.append({"focus":focus,"status":"focus_not_target"}); continue
        helpers=sorted({c for c,m in prefix+helper_path if c!=focus})
        lost_correct=[h for h in helpers
                      if tuple(map(int,baseline_positions[h])) in targets_by_type[int(types[h])]
                      and tuple(map(int,state.cube_position[h])) not in targets_by_type[int(types[h])]]
        support=[h for h in helpers
                 if tuple(map(int,baseline_positions[h])) not in targets_by_type[int(types[h])]]
        stats["macros"]+=1; stats["previously_correct_helpers"]+=len(lost_correct)
        macro_record={"focus":focus,"focus_macro":[list(x) for x in focus_macro],
                      "lost_correct_helpers":lost_correct,"already_wrong_support_helpers":support,
                      "placements_after_focus_macro":_count(state,types,targets_by_type),
                      "helper_tests":[]}
        for restore_cube in lost_correct:
            goals=_empty_goals(state,restore_cube,types,targets,target_types)
            pool=_support_pool(state,restore_cube,focus,goals,baseline_positions,
                               types,targets_by_type,support_cap)
            initial_legal={m for m in range(6) if routes._reason(state,restore_cube,m)[0]}
            frontier=[{"sim":state,"path":[],"score":0}]
            visited={_key(state)}
            restore_record={"cube":restore_cube,"compatible_empty_targets":len(goals),
                            "initial_legal_moves":sorted(initial_legal),
                            "support_pool_size":len(pool),"depths":[],"routes":[]}
            for depth in range(1,3):
                if deadline.expired or deadline.remaining_seconds<=verification_reserve+3: break
                children=[]
                for parent in frontier:
                    parent_sim=parent["sim"]
                    parent_goals=_empty_goals(parent_sim,restore_cube,types,targets,target_types)
                    parent_pool=_support_pool(parent_sim,restore_cube,focus,parent_goals,
                                              baseline_positions,types,targets_by_type,support_cap)
                    # A support cube that was correct at the baseline would
                    # transfer the lost placement elsewhere. Keep this
                    # experiment focused on already-misplaced support cubes.
                    parent_pool=[h for h in parent_pool if h in baseline_wrong_ids]
                    for helper in parent_pool:
                        for move in range(6):
                            if deadline.expired or deadline.remaining_seconds<=verification_reserve+3: break
                            if parent["path"] and parent["path"][-1]==(helper,move^1): continue
                            stats["support_proposals"]+=1
                            allowed,_reason=routes._reason(parent_sim,helper,move)
                            if not allowed:
                                stats["rejected_support_moves"]+=1; continue
                            trial=scaffold._clone_simulator(parent_sim,deadline)
                            if trial is None: break
                            if int(trial.apply_single_update_step(helper,move))!=1:
                                raise RuntimeError("precondition predicate disagreed with ESA simulator")
                            stats["legal_support_moves"]+=1
                            state_key=_key(trial)
                            if state_key in visited: continue
                            visited.add(state_key); stats["unique_support_states"]+=1
                            legal_now=sum(routes._reason(trial,restore_cube,m)[0] for m in range(6))
                            newly=max(0,legal_now-len(initial_legal))
                            place_delta=_count(trial,types,targets_by_type)-baseline_count
                            children.append({"sim":trial,"path":parent["path"]+[(helper,move)],
                                             "score":20*newly+8*place_delta+legal_now,
                                             "new_legal":legal_now,"placement_delta":place_delta})
                children.sort(key=lambda x:(-x["score"],-x["new_legal"],-x["placement_delta"]))
                next_frontier=[]; hashes=set()
                for child in children:
                    h=_key(child["sim"])
                    if h in hashes: continue
                    hashes.add(h); next_frontier.append(child)
                    if len(next_frontier)>=beam_width: break
                restore_record["depths"].append({"depth":depth,"generated":len(children),
                                                 "retained":len(next_frontier)})
                # Try restoration from the most promising states at every
                # depth, before spending budget on another support layer.
                for child in next_frontier[:min(beam_width,8)]:
                    if deadline.expired or deadline.remaining_seconds<=verification_reserve+3: break
                    current_goals=_empty_goals(child["sim"],restore_cube,types,targets,target_types)
                    if not current_goals: continue
                    child_deadline=deadline.child(min(route_seconds,
                                                       max(0.0,deadline.remaining_seconds-verification_reserve-3)))
                    route,route_stats=routes._depth_first_cube_route(
                        child["sim"],restore_cube,current_goals,child_deadline,route_nodes,route_depth)
                    stats["restoration_routes_tested"]+=1
                    route_rec={"support_path":[list(x) for x in child["path"]],
                               "route":[list(x) for x in route] if route else None,
                               "route_stats":route_stats}
                    restore_record["routes"].append(route_rec)
                    if route is None: continue
                    stats["restoration_routes_found"]+=1
                    final=scaffold._clone_simulator(child["sim"],deadline)
                    if final is None: break
                    full_restore=child["path"]+route
                    for cube,move in route:
                        if int(final.apply_single_update_step(cube,move))!=1:
                            raise RuntimeError("restoration route failed official simulator replay")
                    if tuple(map(int,final.cube_position[focus])) not in targets_by_type[int(types[focus])]:
                        continue
                    count=_count(final,types,targets_by_type)
                    if count<=baseline_count: continue
                    extra=focus_macro+full_restore
                    verified,status=_verify_and_save(
                        source_moves,extra,initial,
                        np.asarray(final.cube_position,dtype=np.int64),count,types,
                        targets_by_type,command_limit,udp,deadline,output_dir,
                        focus,restore_cube,child["path"])
                    route_rec["verification"]=status
                    if verified is not None:
                        stats["verified_net_gains"]+=1
                        if best is None or verified["placements"]>best["placements"]:
                            best=verified
                frontier=next_frontier
                if not frontier: break
            restore_record["unique_support_states"]=len(visited)-1
            macro_record["helper_tests"].append(restore_record)
        records.append(macro_record)

    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    summary_path=output_dir/f"enterprise_cooperative_restore_summary_{stamp}.json"
    summary={"algorithm":"cooperative support moves then restore helper",
             "scenario":"Enterprise","source_result":str(source_path),
             "route_summary":str(route_summary),"baseline_placements":baseline_count,
             "best_verified_placements":best["placements"] if best else baseline_count,
             "verified_net_gain":best["placements"]-baseline_count if best else 0,
             "best_verified_result":best["path"] if best else None,
             "best_verified_commands":best["commands"] if best else len(source_moves),
             "statistics":stats,"macro_results":records,
             "elapsed_seconds":deadline.wall_elapsed_seconds,
             "monotonic_elapsed_seconds":deadline.monotonic_elapsed_seconds,
             "deadline_expired":deadline.expired,
             "parameters":{"time_limit_seconds":time_limit,"support_cap":support_cap,
                           "support_policy":"baseline-misplaced cubes only",
                           "beam_width":beam_width,"route_seconds":route_seconds,
                           "route_nodes":route_nodes,"route_depth":route_depth}}
    with summary_path.open("x",encoding="utf-8") as f: json.dump(summary,f,indent=2,ensure_ascii=False)
    summary["summary_file"]=str(summary_path)
    print(json.dumps({k:summary[k] for k in ("baseline_placements","best_verified_placements",
                                           "verified_net_gain","best_verified_result",
                                           "best_verified_commands","statistics","elapsed_seconds",
                                           "deadline_expired","summary_file")},indent=2))
    return summary


def main()->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True,type=Path)
    p.add_argument("--route-summary",required=True,type=Path)
    p.add_argument("--output-root",required=True,type=Path)
    p.add_argument("--time-limit-seconds",type=float,default=90.0)
    p.add_argument("--support-cap",type=int,default=32)
    p.add_argument("--beam-width",type=int,default=12)
    p.add_argument("--route-seconds",type=float,default=1.0)
    p.add_argument("--route-nodes",type=int,default=1000)
    p.add_argument("--route-depth",type=int,default=20)
    a=p.parse_args()
    run(a.source,a.route_summary,a.output_root,a.time_limit_seconds,a.support_cap,
        a.beam_width,a.route_seconds,a.route_nodes,a.route_depth)
    return 0


if __name__=="__main__": raise SystemExit(main())
