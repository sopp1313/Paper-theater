"""주석 도구 테스트 (L2-14).

라벨맵 해시 검사와 쌍 순서가 핵심이다. 해시가 어긋난 주석을 조용히 열면
지표가 전부 거짓이 되고, 순서가 같으면 일치도가 실제보다 높게 나온다.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "annotate"))

import agreement  # noqa: E402
import make_demo  # noqa: E402
import annotate  # noqa: E402
import common  # noqa: E402
import prepare  # noqa: E402

from paper_theater.pixel.relation import boundary_lengths  # noqa: E402

H, W = 128, 1024  # resize_long_side 가 그대로 두는 크기 (장변 1024)


def _labels() -> np.ndarray:
    """세로 띠 세 개. 계약(0..N-1 연속, 4-연결 단일 성분)을 지킨다."""
    lab = np.zeros((H, W), np.int32)
    lab[:, W // 3 : 2 * W // 3] = 1
    lab[:, 2 * W // 3 :] = 2
    return lab


def _photo(path: Path) -> Path:
    from PIL import Image

    rng = np.random.default_rng(0)
    Image.fromarray(rng.integers(0, 255, (H, W, 3), dtype=np.uint8)).save(
        path, quality=95
    )
    return path


@pytest.fixture
def prepared(tmp_path):
    lab = _labels()
    raw = _photo(tmp_path / "p001_landscape_cc0.jpg")
    doc = prepare.prepare_one(
        "p001_landscape_cc0",
        lab,
        raw,
        tau=0.10,
        source="test",
        directory=tmp_path / "annot",
    )
    return {"dir": tmp_path / "annot", "doc": doc, "labels": lab, "raw": raw}


# ---------------------------------------------------------------------------
# 해시
# ---------------------------------------------------------------------------


def test_hash_depends_on_content_and_shape():
    a = _labels()
    b = a.copy()
    b[0, 0] = 1
    assert common.label_map_sha256(a) != common.label_map_sha256(b)
    assert common.label_map_sha256(a) == common.label_map_sha256(a.astype(np.int64))
    assert common.label_map_sha256(a.reshape(W, H)) != common.label_map_sha256(a)


def test_hash_rejects_bad_array():
    with pytest.raises(ValueError):
        common.label_map_sha256(np.zeros((2, 2), np.float32))
    with pytest.raises(ValueError):
        common.label_map_sha256(np.zeros(4, np.int32))


def test_label_map_mismatch_refuses_to_open(prepared):
    p = common.set_paths("p001_landscape_cc0", prepared["dir"])
    tampered = prepared["labels"].copy()
    tampered[0, 0] = 2
    np.savez_compressed(p["labels"], label=tampered)
    with pytest.raises(common.LabelMapMismatch):
        common.load_label_set("p001_landscape_cc0", prepared["dir"])


def test_annotation_of_other_label_map_refused(prepared):
    doc = common.new_annotation(prepared["doc"], "yeeun")
    doc["label_map_sha256"] = "0" * 64
    common.save_json_atomic(
        common.annotation_path("p001_landscape_cc0", "yeeun", prepared["dir"]), doc
    )
    with pytest.raises(common.LabelMapMismatch):
        common.load_annotation(
            "p001_landscape_cc0", "yeeun", prepared["doc"], prepared["dir"]
        )


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------


def test_pairs_match_relation_definition(prepared):
    got = {f"{p['a']}-{p['b']}": p["boundary_len_px"] for p in prepared["doc"]["pairs"]}
    assert got == boundary_lengths(prepared["labels"])
    assert all(p["a"] < p["b"] for p in prepared["doc"]["pairs"])


def test_prepare_writes_three_files(prepared):
    p = common.set_paths("p001_landscape_cc0", prepared["dir"])
    assert all(v.exists() for v in p.values())
    labels, doc = common.load_label_set("p001_landscape_cc0", prepared["dir"])
    assert labels.dtype == np.int32
    assert doc["shape"] == [H, W]
    assert annotate.load_work_image("p001_landscape_cc0", prepared["dir"]).shape == (
        H,
        W,
        3,
    )


def test_prepare_refuses_to_overwrite_annotated_label_map(prepared):
    doc = common.new_annotation(prepared["doc"], "aram")
    common.set_direction(doc, 0, 1, 1)  # 응답이 하나라도 있어야 "주석이 있다"
    common.save_json_atomic(
        common.annotation_path("p001_landscape_cc0", "aram", prepared["dir"]), doc
    )
    changed = prepared["labels"].copy()
    changed[:, W // 3] = 0  # 경계를 한 칸 옮긴다 (계약은 그대로)
    # 라이브러리 함수는 SystemExit 이 아니라 도메인 예외를 올린다. 종료는 main() 의 몫이다
    with pytest.raises(common.LabelMapMismatch):
        prepare.prepare_one(
            "p001_landscape_cc0",
            changed,
            prepared["raw"],
            tau=0.2,
            source="test",
            directory=prepared["dir"],
        )


def test_prepare_refuses_size_mismatch(prepared, tmp_path):
    from PIL import Image

    other = tmp_path / "small.jpg"
    Image.fromarray(np.zeros((100, 400, 3), np.uint8)).save(other)
    with pytest.raises(ValueError):
        prepare.work_image(other, (H, W))


# ---------------------------------------------------------------------------
# 쌍 순서
# ---------------------------------------------------------------------------


def test_pair_order_is_permutation_and_deterministic():
    a = common.pair_order("p001", "yungyo", 120)
    assert sorted(a) == list(range(120))
    assert a == common.pair_order("p001", "yungyo", 120)


def test_pair_order_differs_between_people_and_images():
    assert common.pair_order("p001", "yungyo", 120) != common.pair_order(
        "p001", "yeeun", 120
    )
    assert common.pair_order("p001", "yungyo", 120) != common.pair_order(
        "p002", "yungyo", 120
    )


# ---------------------------------------------------------------------------
# 응답 기록
# ---------------------------------------------------------------------------


def test_set_direction_upserts(prepared):
    doc = common.new_annotation(prepared["doc"], "yungyo")
    common.set_direction(doc, 0, 1, 1)
    common.set_direction(doc, 0, 1, None, confident=False, note="흐릿함")
    assert len(doc["directions"]) == 1
    rec = doc["directions"][0]
    assert (rec["direction"], rec["confident"], rec["note"]) == (None, False, "흐릿함")
    assert rec["annotator"] == "yungyo"


def test_set_direction_validates(prepared):
    doc = common.new_annotation(prepared["doc"], "yungyo")
    with pytest.raises(ValueError):
        common.set_direction(doc, 2, 1, 1)
    with pytest.raises(ValueError):
        common.set_direction(doc, 0, 1, 2)


def test_save_json_atomic_roundtrip(tmp_path):
    p = tmp_path / "a" / "b.json"
    common.save_json_atomic(p, {"가": 1})
    assert json.loads(p.read_text(encoding="utf-8")) == {"가": 1}
    assert not list(p.parent.glob("*.tmp"))


def test_toggle_note_token():
    assert common.toggle_note_token("", "t-junction") == "t-junction"
    assert common.toggle_note_token("t-junction", "t-junction") == ""
    assert common.toggle_note_token("그림자", "t-junction") == "t-junction; 그림자"


# ---------------------------------------------------------------------------
# 화면
# ---------------------------------------------------------------------------


def test_pair_boundaries_keys_match_pairs():
    lab = _labels()
    seams = annotate.pair_boundaries(lab)
    assert set(seams) == set(boundary_lengths(lab))
    for key, pts in seams.items():
        a, b = (int(x) for x in key.split("-"))
        got = lab[pts[:, 0], pts[:, 1]]
        assert set(np.unique(got).tolist()) <= {a, b}


def test_crop_box_stays_inside_and_square():
    lab = _labels()
    pts = annotate.pair_boundaries(lab)["0-1"]
    r0, c0, r1, c1 = annotate.crop_box(pts, lab.shape)
    assert 0 <= r0 < r1 <= H and 0 <= c0 < c1 <= W
    assert (r1 - r0) == (c1 - c0)


def test_compose_frame_size(prepared):
    labels, doc = common.load_label_set("p001_landscape_cc0", prepared["dir"])
    img = annotate.load_work_image("p001_landscape_cc0", prepared["dir"])
    pair = doc["pairs"][0]
    seam = annotate.pair_boundaries(labels)[f"{pair['a']}-{pair['b']}"]
    frame = annotate.compose(img, labels, pair, seam, True, ["a", "b", "c"], None)
    assert frame.shape == (
        annotate.PANEL + annotate.STATUS_H,
        annotate.PANEL * 2 + 2,
        3,
    )


def test_decode_key():
    assert annotate.decode_key(ord("1")) == "front_a"
    assert annotate.decode_key(ord(" ")) == "unknown"
    assert annotate.decode_key(27) == "quit"
    assert annotate.decode_key(-1) is None
    assert annotate.decode_key(2424832) == "prev"


# ---------------------------------------------------------------------------
# 일치도
# ---------------------------------------------------------------------------


def test_fleiss_kappa_perfect_agreement():
    assert agreement.fleiss_kappa([[1, 1, 1], [-1, -1, -1]]) == pytest.approx(1.0)


def test_fleiss_kappa_known_value():
    # 한 쌍에 2:1 — 손으로 계산하면 (1/3 − 5/9) / (1 − 5/9) = −0.5
    assert agreement.fleiss_kappa([[1, 1, -1]]) == pytest.approx(-0.5)


def test_fleiss_kappa_needs_equal_raters():
    with pytest.raises(ValueError):
        agreement.fleiss_kappa([[1, 1, 1], [1, 1]])


def test_cohen_kappa_identical():
    assert agreement.cohen_kappa([1, -1, 0], [1, -1, 0]) == pytest.approx(1.0)


def test_consensus_modes():
    assert agreement.consensus([1, 1, -1], "majority") == 1
    assert agreement.consensus([1, 1, -1], "unanimous") is None
    assert agreement.consensus([1, -1, 0], "majority") is None
    assert agreement.consensus([1, 1, 1], "unanimous") == 1


def _annotate_all(prepared, who, answers):
    doc = common.new_annotation(prepared["doc"], who)
    for pair, direction in zip(prepared["doc"]["pairs"], answers, strict=True):
        common.set_direction(doc, pair["a"], pair["b"], direction)
    common.save_json_atomic(
        common.annotation_path("p001_landscape_cc0", who, prepared["dir"]), doc
    )


def test_summarize_excludes_unknown_pairs(prepared):
    # 띠 세 개라 인접 쌍은 0-1, 1-2 둘이다. 첫 쌍은 한 명이 「모름」 이라 제외된다
    assert [(p["a"], p["b"]) for p in prepared["doc"]["pairs"]] == [(0, 1), (1, 2)]
    _annotate_all(prepared, "yungyo", [None, 1])
    _annotate_all(prepared, "yeeun", [1, 1])
    _annotate_all(prepared, "aram", [1, -1])
    data = agreement.collect("p001_landscape_cc0", common.ANNOTATORS, prepared["dir"])
    s = agreement.summarize(data)
    assert (s["n_complete"], s["n_unknown_excluded"], s["n_usable"]) == (2, 1, 1)
    assert s["truth"]["majority"] == {(1, 2): 1}
    assert s["truth"]["unanimous"] == {}
    assert s["unknown_per_person"]["yungyo"][0] == 1


def test_accuracy_against_relation(prepared, tmp_path):
    rel = tmp_path / "relation.json"
    rel.write_text(
        json.dumps(
            {
                "edges": [
                    {"a": 0, "b": 1, "direction": 1, "kind": "adjacent"},
                    {"a": 1, "b": 2, "direction": 0, "kind": "adjacent"},
                    {"a": 0, "b": 2, "direction": -1, "kind": "nonadjacent"},
                ]
            }
        ),
        encoding="utf-8",
    )
    got = agreement.accuracy({(0, 1): 1, (1, 2): 1, (0, 2): -1}, rel)
    # (1,2) 는 알고리즘이 방향 미정이라 분모에 남되 miss 다. (0,2) 는 비인접이라 pred 에 없다
    assert (got["hit"], got["total"], got["not_in_relation"]) == (1, 2, 1)
    assert got["undecided"] == 1
    assert got["no_occlusion"] == 0


def _relation(tmp_path, edges):
    rel = tmp_path / "relation.json"
    rel.write_text(json.dumps({"edges": edges}), encoding="utf-8")
    return rel


def test_accuracy_does_not_count_no_occlusion_as_hit(tmp_path):
    """주석의 0 은 「가림 없음」, relation 의 0 은 「방향 미정」 이라 뜻이 다르다.

    둘을 == 로 비교하면 알고리즘이 판정하지 못한 쌍이 정답으로 잡혀 G2 가
    부풀려진다. 사람이 0 을 고른 쌍은 relation.json 이 표현할 수 없으므로
    분모에서 빠져야 한다.
    """
    rel = _relation(tmp_path, [{"a": 0, "b": 1, "direction": 0, "kind": "adjacent"}])
    got = agreement.accuracy({(0, 1): 0}, rel)
    assert got["hit"] == 0
    assert got["total"] == 0  # 분모에서 빠진다
    assert got["no_occlusion"] == 1
    assert got["acc"] is None


def test_accuracy_no_occlusion_excluded_whatever_the_prediction(tmp_path):
    """사람이 「가림 없음」 이면 알고리즘이 뭐라 했든 비교 대상이 아니다."""
    rel = _relation(
        tmp_path,
        [
            {"a": 0, "b": 1, "direction": 1, "kind": "adjacent"},
            {"a": 1, "b": 2, "direction": -1, "kind": "adjacent"},
        ],
    )
    got = agreement.accuracy({(0, 1): 0, (1, 2): 0}, rel)
    assert (got["hit"], got["miss"], got["total"]) == (0, 0, 0)
    assert got["no_occlusion"] == 2


def test_accuracy_counts_undecided_prediction_as_miss(tmp_path):
    """알고리즘이 방향 미정이면 gates.md 의 유효 분모 정의상 분모에 남는다."""
    rel = _relation(
        tmp_path,
        [
            {"a": 0, "b": 1, "direction": 0, "kind": "adjacent"},
            {"a": 1, "b": 2, "direction": 1, "kind": "adjacent"},
        ],
    )
    got = agreement.accuracy({(0, 1): 1, (1, 2): 1}, rel)
    assert (got["hit"], got["miss"], got["total"]) == (1, 1, 2)
    assert got["undecided"] == 1
    assert got["acc"] == 0.5


def test_accuracy_wrong_direction_is_a_plain_miss(tmp_path):
    """방향을 반대로 찍은 것은 미정과 달리 undecided 가 아니다."""
    rel = _relation(tmp_path, [{"a": 0, "b": 1, "direction": -1, "kind": "adjacent"}])
    got = agreement.accuracy({(0, 1): 1}, rel)
    assert (got["hit"], got["miss"], got["undecided"]) == (0, 1, 0)


# ---------------------------------------------------------------------------
# 시험용 세트
# ---------------------------------------------------------------------------


def test_demo_labels_keep_contract():
    from paper_theater.pixel.segment import check_contract

    lab = make_demo.demo_labels()
    check_contract(lab)
    assert int(lab.max()) + 1 == len(make_demo.COLORS)


def test_demo_set_opens_in_session(tmp_path):
    import annotate as ann

    lab = make_demo.demo_labels()
    photo = make_demo.demo_photo(lab)
    assert photo.shape == (*lab.shape, 3) and photo.dtype == np.uint8

    from PIL import Image

    src = tmp_path / "demo.source.jpg"
    Image.fromarray(photo).save(src, quality=95)
    doc = prepare.prepare_one(
        "demo", lab, src, tau=None, source="make_demo.py", directory=tmp_path
    )
    assert doc["n_pairs"] >= 8

    ses = ann.Session("demo", "yungyo", tmp_path, ann.load_work_image("demo", tmp_path))
    frame = ses.frame(None)
    assert frame.shape[0] == ann.PANEL + ann.STATUS_H


# ---------------------------------------------------------------------------
# 리뷰 반영 (PR #33)
# ---------------------------------------------------------------------------


def test_prepare_ignores_empty_annotation_file(prepared):
    """창을 열었다 그냥 닫아 생긴 빈 파일은 주석으로 세지 않는다."""
    doc = common.new_annotation(prepared["doc"], "aram")
    common.save_json_atomic(
        common.annotation_path("p001_landscape_cc0", "aram", prepared["dir"]), doc
    )
    changed = prepared["labels"].copy()
    changed[:, W // 3] = 0
    out = prepare.prepare_one(
        "p001_landscape_cc0",
        changed,
        prepared["raw"],
        tau=0.2,
        source="test",
        directory=prepared["dir"],
    )
    assert out["label_map_sha256"] == common.label_map_sha256(changed.astype(np.int32))


def test_prepare_clears_empty_annotation_so_it_can_be_opened(prepared):
    """빈 주석 파일을 남겨두면 해시 검사에 걸려 그 사진을 못 연다."""
    import annotate as ann

    doc = common.new_annotation(prepared["doc"], "yeeun")
    path = common.annotation_path("p001_landscape_cc0", "yeeun", prepared["dir"])
    common.save_json_atomic(path, doc)

    changed = prepared["labels"].copy()
    changed[:, W // 3] = 0
    new_doc = prepare.prepare_one(
        "p001_landscape_cc0",
        changed,
        prepared["raw"],
        tau=0.2,
        source="test",
        directory=prepared["dir"],
    )
    assert not path.exists()  # 치워졌다

    # 새 라벨맵으로 문제없이 열린다
    ses = ann.Session(
        "p001_landscape_cc0",
        "yeeun",
        prepared["dir"],
        ann.load_work_image("p001_landscape_cc0", prepared["dir"]),
    )
    assert ses.answered() == 0
    assert ses.doc["label_map_sha256"] == new_doc["label_map_sha256"]


def test_summarize_with_one_annotator_has_no_kappa(prepared):
    """혼자 주석했으면 일치도도 정답도 없다. 예외를 내지 않는다."""
    _annotate_all(prepared, "yungyo", [1, -1])
    data = agreement.collect("p001_landscape_cc0", common.ANNOTATORS, prepared["dir"])
    s = agreement.summarize(data)
    assert s["solo"] is True
    assert s["fleiss"] is None
    assert s["truth"]["majority"] == {} and s["truth"]["unanimous"] == {}


def test_progress_rejects_stale_annotation(prepared):
    """라벨맵이 다른 주석 파일은 진행률에 세지 않는다."""
    import progress

    _annotate_all(prepared, "yeeun", [1, 1])
    sha = prepared["doc"]["label_map_sha256"]
    assert progress.counts("p001_landscape_cc0", "yeeun", prepared["dir"], sha) == (
        2,
        0,
        False,
    )
    assert progress.counts(
        "p001_landscape_cc0", "yeeun", prepared["dir"], "0" * 64
    ) == (0, 0, True)


def test_note_keeps_t_junction_token():
    """메모를 새로 써도 t-junction 근거는 남는다."""
    assert common.keep_note_token("t-junction", "그림자 때문", "t-junction") == (
        "t-junction; 그림자 때문"
    )
    assert common.keep_note_token("", "그림자 때문", "t-junction") == "그림자 때문"
    assert (
        common.keep_note_token("t-junction", "t-junction; 다시 봄", "t-junction")
        == "t-junction; 다시 봄"
    )
