"""Comprehensive unit tests for Vietnamese preprocessing (including regression tests)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.vi_preprocess import normalize, preprocess, segment, squeeze


def test_teencode_and_elongation():
    assert normalize("sp ko đc tốt quáaaa") == "sản phẩm không được tốt quá"
    assert squeeze("điiii nhanhhhh") == "đi nhanh"


def test_squeeze_preserves_valid_double_letters():
    # Regression tests: squeeze must NOT corrupt brands/teencode like oppo, tgdd, good, shopee
    assert squeeze("oppo") == "oppo"
    assert squeeze("tgdd") == "tgdd"
    assert squeeze("good") == "good"
    assert squeeze("shopee") == "shopee"
    assert "oppo" in normalize("dùng oppo rất good ở tgdd")
    assert "thế giới di động" in normalize("mua ở tgdd rất good")
    assert "tốt" in normalize("máy rất good")


def test_no_false_teencode_corruption():
    # Regression tests: valid words 'bên hông' and 'đk' must NOT be corrupted
    out = normalize("loa ngoài đặt ở bên hông trong đk trời sáng")
    assert "bên hông" in out
    assert "bên không" not in out
    assert "trong được trời sáng" not in out


def test_html_emoji_url_and_phone_cleanup():
    out = normalize("<p>Đẹp 😍 gọi 0912345678 xem https://tiki.vn</p>")
    assert "emo_tích_cực" in out
    assert "0912345678" not in out
    assert "tiki" not in out
    assert "<p>" not in out


def test_tone_normalization():
    assert normalize("hòa mạng thủy tinh") == normalize("hoà mạng thuỷ tinh")


def test_clause_aware_segmentation():
    # Regression test: punctuation must prevent cross-clause token merging ("mượt_pin")
    seg = preprocess("Xài tốt, rất mượt, pin trâu", use_segment=True)
    assert "mượt_pin" not in seg
    assert "pin" in seg
    assert segment("giao hàng nhanh") != ""
