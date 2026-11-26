#!/usr/bin/env python
"""사진 1장 → 깊이 → 그래프 → 순환 처리 → 배정 → 배치 → SVG 까지 한 번에 관통한다 (J6-1).

    python scripts/run_pipeline.py data/raw/p054_portrait_cc0.jpg
    python scripts/run_pipeline.py p054_portrait_cc0              # data/raw 에서 찾는다
    python scripts/run_pipeline.py p054_portrait_cc0 --reuse      # 분할 · 깊이는 있으면 다시 쓴다
    python scripts/run_pipeline.py p054_portrait_cc0 --tau 0.1 --no-matte
    python scripts/run_pipeline.py p054_portrait_cc0 --split      # 순환 처리에 분할 선택지 (Y6-5)
    python scripts/run_pipeline.py p054_portrait_cc0 --no-fill-missed --no-merge-edge   # 예전 기본 (둘 다 끔)
    python scripts/run_pipeline.py p054_portrait_cc0 --k 3        # 시트 수를 3 으로 고정 (웹 다시 돌리기)

**목적은 결과가 아니라 인터페이스 오류를 찾는 것이다.** 단계마다 시간과 성공 여부, 단계 사이
계약 검사 (크기 · id 집합 · 시트 번호) 를 ``pipeline_report.json`` 에 적는다. 단계가 실패하면
그 뒤는 ``skipped`` 로 남기고 끝낸다. 단, 배치 (``place``) 가 안 되면 시트 간격을 ``g_min`` 으로
고르게 둔 **스텁 z** 로 이어 간다 (``stub: true``) — SVG 단계까지 계약을 확인하려는 것이다.

단계
    segment   SAM 분할                  pixel.segment.segment_image
              SAM 이 놓친 화소를 재질문하고 깊이로 채운다 (pixel/missed.py, 기본 켬 · ``--no-fill-missed``
              면 끔). 켜면 depth 를 segment 보다 먼저 돌린다
    depth     깊이 추정                 pixel.depth.estimate_depth
    merge     깊이 범위 병합 (τ)        pixel.merge.merge_regions
              공유 경계 기울기가 ``merge_edge_max`` 를 넘는 쌍은 합치지 않는다 (#185, 기본 켬 ·
              ``--no-merge-edge`` 면 끔). 두 옵션의 함수 기본값 (``segment_image`` · ``merge_regions``) 은
              그대로 끔이다 — 배치 실험 (run_assign_batch 등) 은 바뀌지 않는다
    graph     가림 관계 → RegionGraph   graph.from_relation.graph_from_labels
    cycles    순환 처리                 stages.resolve_stage → contract_merge_groups
              ``--cycles greedy`` (기본, graph.acyclic.resolve_cycles) · ``--cycles ilp`` (정확해,
              graph.acyclic_ilp.resolve_cycles_ilp — mip 필요, 시간 한도 ``--cycles-time-limit``,
              기본 CFG.optimization.exact_solve_timeout_s). 기록: ``method`` · ``proven`` · ``lower_bound``
              (그리디면 둘 다 null)
              ``--split`` 이면 분할 선택지를 켠다. 자르면 라벨맵 · 그래프가 바뀌고, 뒤 단계는
              자른 것을 쓴다 (labels.npy 를 자른 라벨맵으로 덮어쓰고, 분할 전은 labels_merged.npy)
    assign    시트 배정                 assign_cost → Ishikawa → 국소 탐색 (run_assign 과 같다)
              ``--k`` 를 주면 그 K 하나로만 푼다 (기본은 1..상한 중 총비용이 가장 작은 K)
    place     시트별 z                  geometry.place.place   (실패하면 스텁 z)
              배치 후 비인접 간선 재검사 (geometry.recheck, #171). 실제 간격으로 겹쳐 보일 수 없는
              비인접 간선이 있으면 그 간선을 빼고 한 번 다시 배정 · 배치한다. 기록: ``n_redundant`` ·
              ``redundant`` · ``reassigned`` · ``n_reviolated`` (뺀 간선이 새 배치에서 다시 겹치는 수, 고치지 않음).
              다시 배치가 안 되면 첫 결과를 그대로 쓰고 ``reassign_infeasible`` 에 적는다.
              ``final`` 은 최종 시트 맵 기준 배정 지표 (사전등록 E2 4-2 「기록 시점」, assign 단계와 같은
              키) — 재배정했으면 재배정 배정, 아니면 assign 단계 값. assign 단계 기록은 첫 배정이다.
    drawings  시트별 절단 SVG           geometry.drawing.build_sheet_drawings
    print     시트별 인쇄 그림          pixel.print_sheet.compose_sheet_prints (``--no-print`` 면 off)
    assembly  탭 · 바닥판 · 정합 검사   geometry.assembly.build_assembly
    validity  제조 유효성 (통과율)      geometry.validity.evaluate_sheet (run_validity 와 같은 규칙)
    export    웹 뷰어 입력              index.json · assign.json · place.json · graph.json (J6-7) · print_ready.pdf

인쇄 단계
    도면과 같은 (매팅한) 라벨맵 · 배정 · z 로 시트마다 영역 + 노출 띠 (인페인팅) + 지지대 + 프레임을 그린다.
    띠 폭은 두 시트의 z 차에서 나온다. 지지대는 떠 있는 조각의 지지 경로 (기본 직선, ``--support-route occluded`` 면 앞 시트에 가려지는 쪽 최단 경로) 에 w_min 폭을 준 자리다. 인페인터는 ``--print-inpainter`` (기본 lama — simple-lama-inpainting
    과 가중치가 필요하다. ``telea`` 는 OpenCV 대체, 모양만 볼 때. ``none`` 은 띠 없이 plain).
    PNG 는 ``geometry.drawing.print_dpi`` 로 저장되어 왼쪽 위를 맞추면 절단 SVG 와 겹친다.

산출: ``data/out/pipeline/<id>/`` (커밋하지 않는다)
    pipeline_report.json   단계별 기록 + 계약 검사 + 불일치 목록 (``mismatches``)
    params.json            이번 실행의 설정 — 웹 세부 조절 슬라이더가 읽는다 (:func:`run_params`)
    labels.npy · depth.npz · assignment.json · z.json   (labels.npy 는 assignment.json · SVG 와 같은 id.
                                                          분할했으면 자른 라벨맵)
    labels_merged.npy      분할 전 (병합 단계) 라벨맵 — 분할했을 때만
    labels_drawing.npy     도면 · 인쇄가 쓴 (매팅한) 라벨맵. ``--no-matte`` 면 labels.npy 와 같다
    sheet_NN.svg · base.svg · top.svg · side_wall.svg   (top.svg 는 위판, assembly.top_tabs 를 켰을 때)
    print_NN.png · print_NN_flat.png · print.json   시트별 인쇄 그림 (RGBA · 흰 바탕) 과 띠 기록
    validity.json          제조 유효성 — 마스크 · SVG 두 단계 통과율과 위반 목록 (시트 mm 좌표)
    print_ready.pdf · print_ready/   바로 인쇄할 A4 PDF (인쇄 그림 + 절단선) 와 시트별 SVG (make_print_ready.py)
    index.json · assign.json · place.json · graph.json   웹 뷰어 입력. 이 폴더를 그대로 뷰어에 먹인다
                           (index.json 이 시트 · z · 인쇄 그림 · SVG 목록, web/src/lib/drawing.ts 의 IndexFile)
종료 코드: 모든 단계와 계약 검사를 통과하면 0, 아니면 1.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from paper_theater.config import CFG, OptimizationSpec

OUT_DIR = CFG.data_out_dir / "pipeline"
STAGES = (
    "segment",
    "depth",
    "merge",
    "graph",
    "cycles",
    "assign",
    "place",
    "drawings",
    "print",
    "assembly",
    "validity",
    "export",
)


class Report:
    """단계 기록과 계약 불일치를 모은다."""

    def __init__(self, image_id: str, path: Path | None = None):
        self.path = path
        self.doc = {
            "imageId": image_id,
            "stages": {s: {"status": "skipped"} for s in STAGES},
            "mismatches": [],
        }

    def flush(self) -> None:
        """지금까지의 기록을 ``pipeline_report.json`` 에 쓴다. 서버가 진행 상태를 읽는다 (J6-8)."""
        if self.path is not None:
            _write(self.path, json.dumps(self.doc, ensure_ascii=False, indent=2) + "\n")

    def mismatch(self, stage: str, msg: str) -> None:
        print(f"  ! [{stage}] {msg}", flush=True)
        self.doc["mismatches"].append({"stage": stage, "message": msg})

    def run(self, stage: str, fn):
        """단계 하나를 돌린다. 예외는 기록하고 None 을 돌려준다."""
        print(f"[{stage}]", flush=True)
        t0 = time.perf_counter()
        rec = self.doc["stages"][stage]
        rec["status"] = "running"
        self.flush()
        try:
            out = fn(rec)
        except Exception as e:  # noqa: BLE001 - 어떤 계약이 깨졌는지 적는 게 목적
            rec.update(
                status="failed",
                error=f"{type(e).__name__}: {e}",
                traceback=traceback.format_exc(limit=6),
            )
            print(f"  x {rec['error']}", flush=True)
            out = None
        else:
            rec["status"] = "ok"
        rec["seconds"] = round(time.perf_counter() - t0, 2)
        gc.collect()  # SAM · 깊이 모델을 쥔 채 매팅 (numba) 으로 넘어가면 메모리가 모자란다
        self.flush()
        return out

    def off(self, stage: str, why: str) -> None:
        """선택 단계를 끈 채 지나간다. 실패도 건너뜀도 아니다."""
        self.doc["stages"][stage].update(status="off", reason=why)
        self.flush()

    @property
    def ok(self) -> bool:
        return not self.doc["mismatches"] and all(
            s["status"] in ("ok", "off") for s in self.doc["stages"].values()
        )


def resolve_photo(arg: str) -> Path:
    p = Path(arg)
    if p.is_file():
        return p
    for ext in (".jpg", ".jpeg", ".png"):
        q = CFG.data_raw_dir / f"{arg}{ext}"
        if q.is_file():
            return q
    raise SystemExit(f"사진을 찾을 수 없다: {arg}")


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def run_params(k: int | None) -> dict:
    """이번 실행의 설정 (``params.json``). 웹이 슬라이더를 이 값에 놓고, 다시 돌릴 때 서버가 넘긴다.

    θ · g* · λ 는 실제로 쓴 CFG 값이다 (scripts/serve.py 가 PT_* 환경변수로 덮어쓴다).
    λ 는 config 기본값에 대한 배율로 적는다 — 슬라이더의 1.00 이 기본값이다.
    ``k`` 는 고정한 시트 수, None 이면 K 를 골랐다는 뜻이다 (실제 장수는 index.json).
    """
    o, base = CFG.optimization, OptimizationSpec()
    return {
        "thetaDeg": CFG.viewing.theta_deg,
        "gapMm": CFG.placement.gstar_mm,
        "k": k,
        "maxK": CFG.max_sheets_by_thickness,
        "lambda": {
            key: round(getattr(o, name) / getattr(base, name), 4)
            for key, name in (
                ("d", "depth_distortion_weight"),
                ("s", "seam_weight"),
                ("c", "support_weight"),
                ("w", "min_width_weight"),
            )
        },
    }


def run(photo: Path, args) -> Report:
    from paper_theater.geometry.assembly import build_assembly
    from paper_theater.geometry.drawing import build_sheet_drawings
    from paper_theater.graph.from_relation import graph_from_labels
    from paper_theater.pixel.depth import estimate_depth
    from paper_theater.pixel.merge import merge_regions
    from paper_theater.pixel.segment import check_contract, segment_image
    from paper_theater.stages import (
        REASSIGN_METRICS,
        cycle_metrics,
        place_with_recheck,
        resolve_stage,
        solve_assignment_curve,
    )

    image_id = photo.stem
    out = OUT_DIR / image_id
    out.mkdir(parents=True, exist_ok=True)
    rep = Report(image_id, out / "pipeline_report.json")
    # 이번 실행의 선택 — 같은 사진이라도 옵션에 따라 결과가 다르니 함께 남긴다
    rep.doc["options"] = {
        "tau": args.tau,
        "fill_missed": args.fill_missed,
        "merge_edge": args.merge_edge,
        "split": args.split,
        "cycles": args.cycles,
        "k": args.k,
    }
    _write(out / "params.json", json.dumps(run_params(args.k), indent=2) + "\n")
    S: dict = {}  # 단계 사이로 넘기는 값

    # -- segment -----------------------------------------------------------
    def segment(rec):
        # 놓친 화소를 채운 라벨맵은 다른 파일로 둔다 — --reuse 가 섞어 읽지 않게
        cached = out / ("labels_raw_fill.npy" if args.fill_missed else "labels_raw.npy")
        if args.reuse and cached.is_file():
            labels = np.load(cached)
            rec["reused"] = True
        else:
            res = segment_image(
                photo,
                depth=S.get("depth") if args.fill_missed else None,
                fill_missed=args.fill_missed,
            )
            labels = res.labels
            np.save(cached, labels.astype(np.int32))
            rec["n_sam_masks"] = res.stats.n_masks
            if args.fill_missed:
                rec["fill_missed"] = res.meta["stats"]["fill_missed"]
        check_contract(labels)
        rec.update(shape=list(labels.shape), n_regions=int(labels.max()) + 1)
        S["labels0"] = labels

    # -- depth -------------------------------------------------------------
    def depth(rec):
        cached = out / "depth.npz"
        if args.reuse and cached.is_file():
            d = np.load(cached)["depth"]
            rec["reused"] = True
        else:
            res = estimate_depth(photo)
            d = res.depth
            np.savez_compressed(cached, depth=d.astype(np.float32))
            rec["direction_probe"] = res.meta["direction_probe"]
        if "labels0" in S and d.shape != S["labels0"].shape:
            rep.mismatch(
                "depth", f"깊이 {d.shape} ≠ 라벨맵 {S['labels0'].shape} (같은 작업 해상도여야 한다)"
            )
        if d.dtype != np.float32 or not (0.0 <= float(d.min()) and float(d.max()) <= 1.0):
            rep.mismatch("depth", f"깊이 계약 위반: {d.dtype}, 범위 [{d.min()}, {d.max()}]")
        rec.update(shape=list(d.shape), range=[float(d.min()), float(d.max())])
        S["depth"] = d

    if args.fill_missed:  # 놓친 화소를 깊이로 채우려면 깊이가 분할보다 먼저다 (#172)
        rep.run("depth", depth)
        if "depth" in S:
            rep.run("segment", segment)
    else:
        rep.run("segment", segment)
        if "labels0" in S:
            rep.run("depth", depth)

    # -- merge -------------------------------------------------------------
    def merge(rec):
        if args.merge_edge:  # 경계 조건 (#185) — 공유 경계 기울기가 크면 합치지 않는다
            from paper_theater.io.photo import load_photo

            image = load_photo(photo.stem, S["labels0"].shape, photo.parent)
            m = merge_regions(
                S["labels0"], S["depth"], args.tau, image=image, edge_max=CFG.pixel.merge_edge_max
            )
            rec.update(edge_max=m.edge_max, n_blocked=m.n_blocked)
        else:
            m = merge_regions(S["labels0"], S["depth"], args.tau)
        check_contract(m.labels)
        rec.update(tau=args.tau, n_before=m.n_before, n_after=m.n_after, n_merges=m.n_merges)
        np.save(out / "labels.npy", m.labels.astype(np.int32))
        S["labels"] = m.labels

    if "depth" in S and "labels0" in S:  # 채우기를 켜면 깊이가 먼저라 분할 실패를 따로 본다
        rep.run("merge", merge)

    # -- graph -------------------------------------------------------------
    def graph(rec):
        g = graph_from_labels(S["labels"], S["depth"], image_id=image_id)
        ids = set(range(int(S["labels"].max()) + 1))
        gids = {v.region_id for v in g.vertices}
        if gids != ids:
            rep.mismatch("graph", f"정점 id ≠ 라벨 id (차이 {sorted(gids ^ ids)[:10]})")
        rec.update(
            n_vertices=len(g.vertices),
            n_edges=len(g.edges),
            n_undecided=len(g.undecided),
        )
        S["graph"] = g

    if "labels" in S:
        rep.run("graph", graph)

    # -- cycles ------------------------------------------------------------
    def cycles(rec):
        st = resolve_stage(
            S["graph"],
            S["labels"],
            S["depth"],
            split=args.split,
            method=args.cycles,
            time_limit_s=args.cycles_time_limit,
        )
        res, g = st.resolution, st.contracted
        # 정확해만. 순환 성분이 없으면 CycleResolution.proven 은 방법과 무관하게 True (빈 all),
        # lower_bound 는 0 이라 그리디는 따로 비운다 (run_assign_batch.run_one 과 같은 규칙)
        exact = res.method == "ilp"
        rec.update(
            method=res.method,
            proven=res.proven if exact else None,
            lower_bound=res.lower_bound if exact else None,
            n_components=len(res.components),
            n_deleted=len(res.deleted),
            n_merge_groups=len(res.merge_groups),
            n_splits=len(res.splits),
            n_vertices_after=len(g),
        )
        rec.update(cycle_metrics(S["graph"], st))  # 순환 처리 전 (병합 후) 그래프 기준
        # 이전 실행 (다른 --split 설정) 의 찌꺼기가 남아 id 가 섞여 보이지 않게 먼저 지운다
        (out / "labels_merged.npy").unlink(missing_ok=True)
        (out / "labels_split.npy").unlink(missing_ok=True)
        if res.splits:
            # 자른 뒤로는 자른 라벨맵 · 그래프가 기준이다 (id 검사 · 연결성 · 도면 모두).
            # assignment.json · SVG 가 조각 id 라서 labels.npy 도 자른 것이어야 폴더 안 id 가 같다.
            np.save(out / "labels_merged.npy", S["labels"].astype(np.int32))
            np.save(out / "labels.npy", st.labels.astype(np.int32))
            S["labels"], S["graph"] = st.labels, st.graph
            rec["splits"] = [[r, list(p)] for r, p in res.splits]
            rec["labels_merged"] = "labels_merged.npy"
        S.update(resolved=st.resolved, groups=st.merge_groups, contracted=g)

    if "graph" in S:
        rep.run("cycles", cycles)

    # -- assign ------------------------------------------------------------
    def write_assignment(full):
        _write(
            out / "assignment.json",
            json.dumps({str(k): int(v) for k, v in sorted(full.items())}, indent=2) + "\n",
        )

    def assign(rec):
        a = solve_assignment_curve(
            S["graph"],
            S["resolved"],
            S["groups"],
            S["labels"],
            ks=None if args.k is None else [args.k],
        )
        cost, found, full = a.cost, a.found, a.sheet
        ids = {v.region_id for v in S["graph"].vertices}
        if set(full) != ids:
            rep.mismatch(
                "assign",
                f"배정 id ≠ 라벨 id (배정에만 {sorted(set(full) - ids)[:10]}, "
                f"라벨에만 {sorted(ids - set(full))[:10]}) — 축약 전/후 id 확인",
            )
        nums = sorted(set(full.values()))
        if nums != list(range(len(nums))):
            rep.mismatch("assign", f"시트 번호가 0..n-1 연속이 아니다: {nums}")
        # 첫 배정 기준이다 — 재검사로 재배정하면 최종 시트 맵 기준 지표는 place 단계의 ``final``
        rec.update(K=cost.K, n_sheets=len(nums), total_cost=found.total)
        chosen = a.chosen
        for k in REASSIGN_METRICS:
            rec[k] = chosen[k]
        rec["curve"] = a.curve
        write_assignment(full)
        S["sheet"], S["K"] = full, cost.K
        S["assign_metrics"] = {
            k: rec[k] for k in ("n_sheets", "total_cost", *REASSIGN_METRICS)
        }

    if "contracted" in S:
        rep.run("assign", assign)

    # -- place -------------------------------------------------------------
    def place_stage(rec):
        # 배치 → 비인접 간선 재검사 → 불필요 간선이 있으면 빼고 재배정 · 재배치 1회 (#171).
        # 배치가 안 돼도 SVG 단계 계약은 봐야 한다 — 고른 간격 스텁 z 로 이어 간다.
        # 재배정은 assign 단계에서 고른 K 하나로만 다시 푼다
        pl = place_with_recheck(
            S["sheet"], S["resolved"], S["groups"], S["graph"], S["labels"], K=S["K"]
        )
        rec.update(pl.record)
        # 최종 시트 맵 기준 배정 지표 (E2 4-2 「기록 시점」). 키는 assign 단계와 같다
        if pl.reassigned:
            final = {k: pl.record[f"{k}_after"] for k in REASSIGN_METRICS}
            final.update(
                n_sheets=pl.record["n_sheets_after"], total_cost=pl.record["total_cost_after"]
            )
        else:
            final = dict(S["assign_metrics"])
        rec["final"] = {
            k: final[k] for k in ("n_sheets", "total_cost", *REASSIGN_METRICS)
        }
        if pl.stub:
            rep.mismatch("place", f"배치 불가 → 스텁 z 로 이어 감: {pl.infeasible}")
        if pl.reassign_infeasible is not None:
            rep.mismatch("place", f"재검사 재배치 불가 → 첫 배치를 씀: {pl.reassign_infeasible}")
        if pl.reassigned:
            write_assignment(pl.sheet)
            S["sheet"] = pl.sheet
        z = pl.z
        nums = set(S["sheet"].values())
        if set(z) != set(range(max(nums) + 1)):
            rep.mismatch("place", f"z 키 {sorted(z)} ≠ 시트 0..{max(nums)}")
        rec["z_mm"] = {str(k): round(v, 4) for k, v in z.items()}
        _write(out / "z.json", json.dumps(rec["z_mm"], indent=2) + "\n")
        S["z"] = z

    if "sheet" in S:
        rep.run("place", place_stage)

    # -- drawings ----------------------------------------------------------
    def drawings(rec):
        from paper_theater.io.photo import load_photo

        image = None if args.no_matte else load_photo(photo.stem, S["labels"].shape, photo.parent)
        S["image"] = image
        # 인쇄 그림과 같은 모양이 되도록 노출 띠 · 지지대를 시트 마스크에 더한다 (인쇄 plain 이면 띠 없이)
        d = build_sheet_drawings(
            image,
            S["labels"],
            S["sheet"],
            matte=not args.no_matte,
            title=image_id,
            z_mm=S["z"],
            bands=args.print_inpainter != "none",
            support_route=args.support_route,
        )
        got = {s.sheet for s in d.sheets}
        if got != set(S["z"]):
            rep.mismatch("drawings", f"도면 시트 {sorted(got)} ≠ z 시트 {sorted(S['z'])}")
        rec.update(
            n_sheets=len(d.sheets),
            min_iou=round(min(s.iou for s in d.sheets), 5),
            n_floating=sum(len(s.floating) for s in d.sheets),
        )
        S["drawings"] = d
        # 도면 · 인쇄와 같은 (매팅한) 라벨맵. 측정용 인쇄 (scripts/r4/pvr_prepare.py) 가 읽는다
        np.save(out / "labels_drawing.npy", d.labels.astype(np.int32))

    if "z" in S:
        rep.run("drawings", drawings)

    # -- print -------------------------------------------------------------
    def print_stage(rec):
        from paper_theater.io.photo import load_photo
        from paper_theater.pixel.print_sheet import (
            compose_sheet_prints,
            save_sheet_prints,
        )

        image = S.get("image")
        if image is None:
            image = load_photo(photo.stem, S["labels"].shape, photo.parent)
        labels = S["drawings"].labels  # 도면과 같은 (매팅한) 라벨맵
        mode = "plain" if args.print_inpainter == "none" else "inpaint"
        inpainter = None
        if mode == "inpaint":
            if args.print_inpainter == "telea":
                from paper_theater.pixel.print_sheet import telea_inpainter

                inpainter = telea_inpainter()
            else:
                from paper_theater.pixel.inpaint import load_lama_inpainter

                inpainter = load_lama_inpainter()
        prints = compose_sheet_prints(
            image,
            labels,
            S["sheet"],
            S["z"],
            mode=mode,
            inpainter=inpainter,
            support_route=args.support_route,
        )
        got = {p.sheet for p in prints.sheets}
        if got != set(S["z"]):
            rep.mismatch("print", f"인쇄 시트 {sorted(got)} ≠ z 시트 {sorted(S['z'])}")
        by_sheet = {p.sheet: p for p in prints.sheets}
        for dsheet in S["drawings"].sheets:
            p = by_sheet.get(dsheet.sheet)
            if p is None:
                rep.mismatch("print", f"도면 시트 {dsheet.sheet} 의 인쇄 그림이 없다")
            elif not (p.mask | ~dsheet.mask).all():
                rep.mismatch(
                    "print", f"시트 {p.sheet}: 도면 마스크에 그림이 없는 화소가 있다"
                )
        for old in (*out.glob("print_*.png"), out / "print.json"):
            old.unlink(missing_ok=True)
        save_sheet_prints(prints, out)
        _write(
            out / "print.json",
            json.dumps(
                {
                    "imageId": image_id,
                    "inpainter": args.print_inpainter if mode == "inpaint" else None,
                    **prints.to_doc(),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )
        rec.update(
            mode=mode,
            inpainter=args.print_inpainter if mode == "inpaint" else None,
            n_sheets=len(prints.sheets),
            n_band_px=sum(p.n_band_px for p in prints.sheets),
            n_band_pairs=sum(len(p.bands) for p in prints.sheets),
            n_support_px=sum(p.n_support_px for p in prints.sheets),
            n_supports=sum(len(p.supports) for p in prints.sheets),
            support_route=args.support_route or CFG.drawing.support_route,
            dpi=round(prints.dpi, 3),
        )

    if "drawings" in S:
        if args.no_print:
            rep.off("print", "--no-print")
        else:
            rep.run("print", print_stage)

    # -- assembly ----------------------------------------------------------
    def assembly(rec):
        a = build_assembly(S["drawings"], S["z"], title=image_id)
        for old in (
            *out.glob("sheet_*.svg"),
            out / "base.svg",
            out / "top.svg",
            out / "side_wall.svg",
        ):
            old.unlink(missing_ok=True)
        for s in a.sheets:
            _write(out / f"sheet_{s.sheet:02d}.svg", s.svg)
        _write(out / "base.svg", a.base_svg)
        if a.top_svg is not None:
            _write(out / "top.svg", a.top_svg)
        if a.side_wall_svg is not None:
            _write(out / "side_wall.svg", a.side_wall_svg)
        c = a.check
        rec.update(check_ok=c.ok, problems=list(c.problems), n_slots=c.n_slots)
        if not c.ok:
            rep.mismatch("assembly", "정합 검사 실패: " + "; ".join(c.problems))

    if "drawings" in S:
        rep.run("assembly", assembly)

    # -- validity ----------------------------------------------------------
    def validity(rec):
        from paper_theater.geometry.validity import (
            evaluate_sheet,
            mask_canvas,
            rasterize_sheet,
            read_svg,
        )
        from paper_theater.metrics.validity_rate import compare, summarize

        labels = S["drawings"].labels
        mask_res, svg_res = [], []
        for d in S["drawings"].sheets:
            mask_res.append(evaluate_sheet(mask_canvas(d.mask), labels, S["sheet"], d.sheet))
            svg = read_svg(out / f"sheet_{d.sheet:02d}.svg")
            svg_res.append(
                evaluate_sheet(rasterize_sheet(svg, labels.shape), labels, S["sheet"], d.sheet)
            )
        mask_v, svg_v = summarize("mask", mask_res), summarize("svg", svg_res)

        def stage_doc(v) -> dict:
            return {
                "n_pieces": v.n_pieces,
                "n_violating": v.n_violating,
                "rate": round(v.rate, 6),
                "violating": sorted(v.violating),
                "by_kind": v.by_kind,
                "n_frame": v.n_frame,
                "violations": [x.to_json() for x in v.violations],
            }

        _write(
            out / "validity.json",
            json.dumps(
                {
                    "imageId": image_id,
                    "coords": "시트 SVG mm 좌표 (원점 = 사진 왼쪽 위, y 아래)",
                    "mask": stage_doc(mask_v),
                    "svg": stage_doc(svg_v),
                    "compare": compare(mask_v, svg_v),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
        )
        rec.update(
            n_pieces=svg_v.n_pieces,
            mask_rate=round(mask_v.rate, 4),
            svg_rate=round(svg_v.rate, 4),
            n_violating=svg_v.n_violating,
            by_kind=svg_v.by_kind,
        )

    if "drawings" in S and rep.doc["stages"]["assembly"]["status"] == "ok":
        rep.run("validity", validity)

    # -- export ------------------------------------------------------------
    def export(rec):
        files = sorted(p.name for p in out.glob("sheet_*.svg"))
        if len(files) != len(S["z"]):
            rep.mismatch("export", f"시트 SVG {len(files)} 장 ≠ z 시트 {len(S['z'])} 장")
        sheets = []
        for k in sorted(S["z"]):
            png = out / f"print_{k:02d}.png"
            sheets.append(
                {
                    "sheet": k,
                    "file": f"sheet_{k:02d}.svg",
                    "print": png.name if png.is_file() else None,
                    "zMm": round(S["z"][k], 4),
                }
            )
        from paper_theater.io import schema

        schema.dump(S["resolved"], out / "graph.json")  # 배정과 같은 id (순환 해소 · 병합 전 그래프)

        # 그래프 뷰가 사진 위에 정점을 놓도록: 작업 해상도 사진과 영역 중심 (x = 열, y = 행 [px])
        from PIL import Image

        from paper_theater.io.photo import load_photo

        image = S.get("image")
        if image is None:
            image = load_photo(photo.stem, S["labels"].shape, photo.parent)
        Image.fromarray(image).save(out / "photo.jpg", quality=90)
        labels = S["labels"]
        h, w = labels.shape
        n_px = np.bincount(labels.ravel())
        rows = np.bincount(labels.ravel(), weights=np.repeat(np.arange(h), w))
        cols = np.bincount(labels.ravel(), weights=np.tile(np.arange(w), h))
        centroids = {
            str(r): [round(float(cols[r] / n_px[r]), 1), round(float(rows[r] / n_px[r]), 1)]
            for r in np.nonzero(n_px)[0]
        }
        gids = {v.region_id for v in S["resolved"].vertices}
        if {int(r) for r in centroids} != gids:
            rep.mismatch("export", "영역 중심의 id ≠ 그래프 정점 id")
        _write(
            out / "centroids.json",
            json.dumps(
                {"imageId": image_id, "width": w, "height": h, "centroids": centroids},
                indent=2,
            )
            + "\n",
        )
        # 바로 인쇄할 PDF (인쇄 그림 + 절단선, A4 실제 크기). 실패해도 나머지 웹 입력은 쓴다
        ready = out / "print_ready.pdf"
        ready.unlink(missing_ok=True)
        try:
            sys.path.insert(0, str(ROOT / "scripts"))
            from make_print_ready import build_print_ready

            build_print_ready(out, pdf=ready)
        except Exception as exc:  # noqa: BLE001
            rep.mismatch("export", f"print_ready.pdf 를 만들지 못했다: {exc!r}")
        side = out / "side_wall.svg"
        top = out / "top.svg"
        index = {
            "imageId": image_id,
            "unit": "mm",
            "sheets": sheets,
            "base": "base.svg",
            "top": top.name if top.is_file() else None,
            "sideWall": side.name if side.is_file() else None,
            "graph": "graph.json",
            "photo": "photo.jpg",
            "centroids": "centroids.json",
            "validity": "validity.json" if (out / "validity.json").is_file() else None,
            "printReady": ready.name if ready.is_file() else None,
        }
        _write(out / "index.json", json.dumps(index, ensure_ascii=False, indent=2) + "\n")
        region_to_sheet = {str(r): int(k) for r, k in sorted(S["sheet"].items())}
        _write(
            out / "assign.json",
            json.dumps({"imageId": image_id, "regionToSheet": region_to_sheet}, indent=2) + "\n",
        )
        sheet_z = {str(k): round(v, 4) for k, v in sorted(S["z"].items())}
        _write(
            out / "place.json",
            json.dumps({"imageId": image_id, "sheetZ": sheet_z}, indent=2) + "\n",
        )
        rec.update(n_sheets=len(sheets), n_print=sum(1 for x in sheets if x["print"]))

    if "drawings" in S and rep.doc["stages"]["assembly"]["status"] == "ok":
        rep.run("export", export)

    return rep


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("photo", help="사진 경로 또는 data/raw 의 id")
    p.add_argument(
        "--tau",
        type=float,
        default=CFG.pixel.merge_depth_range_tau,
        help="깊이 범위 병합 τ (기본 %(default)s = config 의 merge_depth_range_tau, PT_TAU 로 덮어씀)",
    )
    p.add_argument("--reuse", action="store_true", help="분할 · 깊이 결과가 있으면 다시 쓴다")
    p.add_argument("--no-matte", action="store_true", help="매팅하지 않는다")
    p.add_argument(
        "--support-route",
        choices=("straight", "occluded"),
        default=None,
        help="지지대 경로 (기본 CFG.drawing.support_route). occluded = 앞 시트에 가려지는 쪽 최단 경로 (#197)",
    )
    p.add_argument("--split", action="store_true", help="순환 처리에 분할 선택지를 켠다")
    p.add_argument(
        "--k",
        type=int,
        default=None,
        help="시트 수 K 를 이 값으로 고정한다 (기본: 1..max_sheets_by_thickness 중 총비용 최소)",
    )
    p.add_argument(
        "--cycles",
        choices=["greedy", "ilp"],
        default="greedy",
        help="순환 처리 방법. greedy (기본) · ilp (정확해, mip 필요)",
    )
    p.add_argument(
        "--cycles-time-limit",
        type=float,
        default=None,
        help="--cycles ilp 의 시간 한도 [s] (기본 config 의 exact_solve_timeout_s)",
    )
    p.add_argument("--no-print", action="store_true", help="인쇄 그림 단계를 끈다")
    p.add_argument(
        "--fill-missed",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="SAM 이 놓친 화소를 재질문하고 깊이로 채운다 (깊이를 분할보다 먼저 계산, pixel/missed.py). 기본 켬",
    )
    p.add_argument(
        "--merge-edge",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="병합 경계 조건: 공유 경계 기울기가 merge_edge_max 를 넘는 쌍은 합치지 않는다 (pixel/merge.py). 기본 켬",
    )
    p.add_argument(
        "--print-inpainter",
        choices=["lama", "telea", "none"],
        default="lama",
        help="인쇄 띠 인페인터. lama (기본) · telea (OpenCV 대체) · none (띠 없이 plain)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    photo = resolve_photo(args.photo)
    rep = run(photo, args)
    out = OUT_DIR / photo.stem
    _write(
        out / "pipeline_report.json",
        json.dumps(rep.doc, ensure_ascii=False, indent=2) + "\n",
    )
    print("\n단계 요약")
    for s, r in rep.doc["stages"].items():
        extra = f" — {r['error']}" if r["status"] == "failed" else ""
        print(f"  {s:9s} {r['status']:8s} {r.get('seconds', '')}{extra}")
    print(f"계약 불일치 {len(rep.doc['mismatches'])}건 → {out.relative_to(ROOT).as_posix()}")
    return 0 if rep.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
