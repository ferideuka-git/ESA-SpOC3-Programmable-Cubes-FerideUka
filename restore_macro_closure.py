"""Close the restoration set for previously successful Enterprise macros.

The input is the saved cooperative restore report. For each legal route found
there, this script identifies every cube that was correct in the original
1,236 state but is now misplaced, then tries to restore all of them in different
orders. This checks the whole dependency group instead of stopping after one
helper reaches a Target.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import itertools
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT=Path(__file__).resolve().parent
ESA_DIR=ROOT/"SpOC3-main"/"Challenge 3 Programmable Cubes"
sys.path.insert(0,str(ROOT)); sys.path.insert(0,str(ESA_DIR))

import occupied_target_chain_planner as replay_tools  # noqa:E402
import scaffold_mobility_search as scaffold  # noqa:E402
import two_scaffold_route_search as routes  # noqa:E402
from programmable_cubes_UDP import ProgrammableCubes,programmable_cubes_UDP  # noqa:E402
from search_deadline import SearchDeadline  # noqa:E402


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def _count(sim:ProgrammableCubes,types:np.ndarray,targets_by_type:list[set[tuple[int,int,int]]])->int:
    return int(replay_tools.exact_matches(np.asarray(sim.cube_position),types,targets_by_type))


def _empty(sim:ProgrammableCubes,cube:int,types:np.ndarray,targets:np.ndarray,
           target_types:np.ndarray)->set[tuple[int,int,int]]:
    occupied={tuple(map(int,p)) for p in sim.cube_position}; typ=int(types[cube])
    return {tuple(map(int,p)) for p,t in zip(targets,target_types)
            if int(t)==typ and tuple(map(int,p)) not in occupied}


def _verify(source_moves:list[tuple[int,int]],extra:list[tuple[int,int]],initial:np.ndarray,
            expected:np.ndarray,count_expected:int,types:np.ndarray,
            targets_by_type:list[set[tuple[int,int,int]]],udp:Any,limit:int,
            deadline:SearchDeadline,out_dir:Path,focus:int,restored:list[int])->tuple[dict|None,str]:
    moves=source_moves+extra
    if len(moves)>limit:return None,"command_limit"
    sim=ProgrammableCubes(initial.copy())
    for i,(cube,move) in enumerate(moves):
        if i%128==0 and deadline.expired:return None,"deadline_replay"
        if int(sim.apply_single_update_step(cube,move,step=i))!=1:return None,f"replay_reject_{i}"
    final=np.asarray(sim.cube_position,dtype=np.int64)
    if not np.array_equal(final,expected):return None,"final_state_mismatch"
    count=_count(sim,types,targets_by_type)
    if count!=count_expected:return None,"placement_mismatch"
    fitness=float(np.asarray(udp.fitness(replay_tools.make_chromosome(moves))).reshape(-1)[0])
    if not np.array_equal(final,np.asarray(udp.final_cube_positions,dtype=np.int64)):
        return None,"udp_positions_mismatch"
    if deadline.expired:return None,"deadline_fitness"
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    path=out_dir/f"enterprise_macro_closure_{stamp}.json"
    payload={"algorithm":"complete restoration closure after target macro",
             "scenario":"Enterprise","correct_cubes":count,
             "incorrect_cubes":len(types)-count,
             "all_positions_and_types_match_target":count==len(types),
             "commands":len(moves),"official_command_limit":limit,"fitness":fitness,
             "chromosome":replay_tools.make_chromosome(moves).tolist(),
             "final_positions":final.tolist(),"replay_status":"PASS",
             "independent_replay":True,"accepted_commands":len(moves),
             "saved_positions_match":True,"udp_positions_match":True,
             "fitness_matches_udp":True,"focus_cube":focus,
             "restored_baseline_correct_cubes":restored,
             "appended_macro":[list(x) for x in extra]}
    with path.open("x",encoding="utf-8") as f:json.dump(payload,f,ensure_ascii=False,separators=(",",":"))
    return {"path":str(path),"placements":count,"commands":len(moves),"fitness":fitness},"PASS"


def run(source_path:Path,route_report:Path,output_root:Path,time_limit:float,
        route_seconds:float,route_nodes:int,route_depth:int,max_group:int)->dict[str,Any]:
    deadline=SearchDeadline(time_limit); cwd=Path.cwd()
    source_path=(source_path if source_path.is_absolute() else cwd/source_path).resolve()
    route_report=(route_report if route_report.is_absolute() else cwd/route_report).resolve()
    output_root=(output_root if output_root.is_absolute() else cwd/output_root).resolve()
    source_doc=json.loads(source_path.read_text(encoding="utf-8")); source=source_doc.get("best_verified_official_result",source_doc.get("best",source_doc))
    report=json.loads(route_report.read_text(encoding="utf-8"))
    if Path(str(report.get("source_result",""))).resolve()!=source_path:
        raise ValueError("Cooperative restore report uses a different baseline")
    run_stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    out_dir=output_root/"Enterprise"; out_dir.mkdir(parents=True,exist_ok=True)
    partial_path=out_dir/f"enterprise_macro_closure_partial_{run_stamp}.json"
    os.chdir(ESA_DIR); udp=programmable_cubes_UDP("Enterprise"); data=Path(udp.setup["path"])
    initial=np.asarray(np.load(data/"Initial_Config.npy"),dtype=np.int64)
    types=np.asarray(np.load(data/"Initial_Cube_Types.npy"),dtype=np.int64)
    targets=np.asarray(np.load(data/"Target_Config.npy"),dtype=np.int64)
    target_types=np.asarray(np.load(data/"Target_Cube_Types.npy"),dtype=np.int64)
    limit=int(udp.setup["max_cmds"]); source_moves=replay_tools.parse_chromosome(source["chromosome"],limit)
    base=ProgrammableCubes(initial.copy())
    replayed=0
    for i,(cube,move) in enumerate(source_moves):
        if i%64==0 and deadline.expired:
            partial={"algorithm":"complete restoration closure after target macro",
                     "scenario":"Enterprise","source_result":str(source_path),
                     "cooperative_restore_report":str(route_report),
                     "status":"TIME_LIMIT_DURING_WARM_START_REPLAY",
                     "warm_start_commands":len(source_moves),"warm_start_commands_replayed":replayed,
                     "elapsed_seconds":deadline.wall_elapsed_seconds,
                     "monotonic_elapsed_seconds":deadline.monotonic_elapsed_seconds,
                     "time_limit_seconds":time_limit}
            _atomic_json(partial_path,partial)
            print(json.dumps({**partial,"partial_file":str(partial_path)},indent=2),flush=True)
            return partial
        if int(base.apply_single_update_step(cube,move,step=i))!=1:raise ValueError(f"baseline rejected {i}")
        replayed=i+1
    if deadline.expired:
        partial={"algorithm":"complete restoration closure after target macro",
                 "scenario":"Enterprise","source_result":str(source_path),
                 "cooperative_restore_report":str(route_report),
                 "status":"TIME_LIMIT_AFTER_WARM_START_REPLAY",
                 "warm_start_commands":len(source_moves),"warm_start_commands_replayed":replayed,
                 "elapsed_seconds":deadline.wall_elapsed_seconds,
                 "monotonic_elapsed_seconds":deadline.monotonic_elapsed_seconds,
                 "time_limit_seconds":time_limit}
        _atomic_json(partial_path,partial)
        print(json.dumps({**partial,"partial_file":str(partial_path)},indent=2),flush=True)
        return partial
    base_pos=np.asarray(base.cube_position,dtype=np.int64)
    if not np.array_equal(base_pos,np.asarray(source["final_positions"],dtype=np.int64)):
        raise ValueError("baseline final positions mismatch")
    tsets=replay_tools.make_target_sets(targets,target_types,int(max(types.max(),target_types.max()))+1)
    baseline=_count(base,types,tsets)
    baseline_correct={i for i,p in enumerate(base_pos)
                      if tuple(map(int,p)) in tsets[int(types[i])]}
    records=[]; best=None; route_attempts=0; route_successes=0; groups=0
    reserve=max(10.0,min(20.0,time_limit*0.25))
    for macro_row in report.get("macro_results",[]):
        focus=int(macro_row["focus"])
        prefix=[tuple(map(int,x)) for x in macro_row["focus_macro"]]
        for helper_row in macro_row.get("helper_tests",[]):
            restore_cube=int(helper_row["cube"])
            for route_row in helper_row.get("routes",[]):
                first_route=route_row.get("route")
                if first_route is None or deadline.expired or deadline.remaining_seconds<=reserve+2:continue
                support_path=[tuple(map(int,x)) for x in route_row["support_path"]]
                first_route=[tuple(map(int,x)) for x in first_route]
                first_macro=prefix+support_path+first_route
                after=scaffold._clone_simulator(base,deadline)
                if after is None:break
                legal=True
                for cube,move in first_macro:
                    if not routes._reason(after,cube,move)[0] or int(after.apply_single_update_step(cube,move))!=1:
                        legal=False;break
                if not legal:continue
                current=np.asarray(after.cube_position,dtype=np.int64)
                misplaced_originally_correct=sorted(
                    i for i in baseline_correct
                    if tuple(map(int,current[i])) not in tsets[int(types[i])]
                )
                focus_ok=tuple(map(int,current[focus])) in tsets[int(types[focus])]
                row={"focus":focus,"first_restored_cube":restore_cube,
                     "support_path":[list(x) for x in support_path],
                     "first_route":[list(x) for x in first_route],
                     "placements_after_first_restore":_count(after,types,tsets),
                     "focus_still_target":focus_ok,
                     "remaining_baseline_correct_cubes_to_restore":misplaced_originally_correct,
                     "restoration_orders":[]}
                if not focus_ok or len(misplaced_originally_correct)>max_group:
                    row["status"]="focus_lost_or_group_over_limit";records.append(row);continue
                groups+=1
                orders=list(itertools.permutations(misplaced_originally_correct)) if misplaced_originally_correct else [()]
                for order in orders:
                    if deadline.expired or deadline.remaining_seconds<=reserve+2:break
                    trial=scaffold._clone_simulator(after,deadline)
                    if trial is None:break
                    appended=list(first_macro); route_results=[]; order_ok=True
                    for cube in order:
                        if tuple(map(int,trial.cube_position[cube])) in tsets[int(types[cube])]:continue
                        goals=_empty(trial,cube,types,targets,target_types)
                        if not goals:order_ok=False;break
                        child_deadline=deadline.child(min(route_seconds,
                                                         max(0.0,deadline.remaining_seconds-reserve-2)))
                        route,stats=routes._depth_first_cube_route(trial,cube,goals,child_deadline,
                                                                    route_nodes,route_depth)
                        route_attempts+=1
                        route_results.append({"cube":cube,"route":[list(x) for x in route] if route else None,
                                              "stats":stats})
                        if route is None:order_ok=False;break
                        route_successes+=1
                        for c,m in route:
                            if int(trial.apply_single_update_step(c,m))!=1:raise RuntimeError("restore route rejected")
                            appended.append((c,m))
                    order_record={"order":list(order),"routes":route_results,"status":"no_route"}
                    if order_ok and tuple(map(int,trial.cube_position[focus])) in tsets[int(types[focus])]:
                        count=_count(trial,types,tsets)
                        order_record["final_placements"]=count
                        if count>baseline:
                            verified,status=_verify(source_moves,appended,initial,
                                np.asarray(trial.cube_position,dtype=np.int64),count,types,tsets,
                                udp,limit,deadline,out_dir,focus,misplaced_originally_correct)
                            order_record["verification"]=status
                            if verified is not None:
                                order_record["status"]="verified_gain";order_record["verified_result"]=verified["path"]
                                if best is None or verified["placements"]>best["placements"]:best=verified
                        else:order_record["status"]="no_net_gain"
                    row["restoration_orders"].append(order_record)
                row["status"]="gain_verified" if any(x["status"]=="verified_gain" for x in row["restoration_orders"]) else "closure_incomplete_or_no_gain"
                records.append(row)
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
    summary_path=out_dir/f"enterprise_macro_closure_summary_{stamp}.json"
    summary={"algorithm":"complete restoration closure after target macro","scenario":"Enterprise",
             "source_result":str(source_path),"cooperative_restore_report":str(route_report),
             "baseline_placements":baseline,"best_verified_placements":best["placements"] if best else baseline,
             "verified_net_gain":best["placements"]-baseline if best else 0,
             "best_verified_result":best["path"] if best else None,
             "best_verified_commands":best["commands"] if best else len(source_moves),
             "restoration_groups":groups,"restoration_routes_tested":route_attempts,
             "restoration_routes_found":route_successes,"results":records,
             "elapsed_seconds":deadline.wall_elapsed_seconds,
             "monotonic_elapsed_seconds":deadline.monotonic_elapsed_seconds,
             "deadline_expired":deadline.expired,"verification_reserve_seconds":reserve,
             "parameters":{"time_limit_seconds":time_limit,"route_seconds":route_seconds,
                           "route_nodes":route_nodes,"route_depth":route_depth,"max_group":max_group}}
    _atomic_json(summary_path,summary)
    summary["summary_file"]=str(summary_path)
    print(json.dumps({k:summary[k] for k in ("baseline_placements","best_verified_placements",
        "verified_net_gain","best_verified_result","restoration_groups","restoration_routes_tested",
        "restoration_routes_found","elapsed_seconds","deadline_expired","summary_file")},indent=2))
    return summary


def main()->int:
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",required=True,type=Path);p.add_argument("--route-report",required=True,type=Path)
    p.add_argument("--output-root",required=True,type=Path);p.add_argument("--time-limit-seconds",type=float,default=60)
    p.add_argument("--route-seconds",type=float,default=0.5);p.add_argument("--route-nodes",type=int,default=1000)
    p.add_argument("--route-depth",type=int,default=16);p.add_argument("--max-group",type=int,default=4)
    a=p.parse_args();run(a.source,a.route_report,a.output_root,a.time_limit_seconds,
                          a.route_seconds,a.route_nodes,a.route_depth,a.max_group);return 0


if __name__=="__main__":raise SystemExit(main())
