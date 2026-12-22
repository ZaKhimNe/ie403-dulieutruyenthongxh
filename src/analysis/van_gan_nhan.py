"""Phần việc của Vân: gán kiểu implicit (D1), gán "cần ngữ cảnh" (D2), trọng số lớp.

Chạy hoàn toàn trên máy; chỉ lệnh dich gọi mạng, để TẢI model dịch lần đầu (không gửi bình luận đi đâu). Màn hình và so_lieu_*.md chỉ có SỐ, không có bình luận.
Đặt file này vào src/ của repo, chạy từ thư mục gốc repo:

  python src/analysis/van_gan_nhan.py tao          # tạo D1_kieu_implicit.xlsx, D2_can_ngu_canh.xlsx (chỉ có Lượt 1)
  python src/analysis/van_gan_nhan.py dich         # thêm cột bản dịch tiếng Việt (model chạy trên máy) + sheet Huong_dan
  python src/analysis/van_gan_nhan.py luot2        # gán xong Lượt 1 -> thêm sheet Luot_2 (có title + mô tả)
  python src/analysis/van_gan_nhan.py kiemtra      # còn thiếu / sai ô nào
  python src/analysis/van_gan_nhan.py phantich     # số liệu + biểu đồ giai đoạn A
  python src/analysis/van_gan_nhan.py trongso --run_ts <EXP_ID của mình> --run_goc <EXP_ID baseline>   # giai đoạn B
  python src/analysis/van_gan_nhan.py nop          # bản nộp: bỏ cột bình luận, chỉ còn ID + nhãn

Kết quả: analysis_local/van/ (có .gitignore riêng, không bị commit).
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # src/
from data import ID_COL, load_train  # noqa: E402
from metrics import HATE_CLASSES, macro_f1  # noqa: E402
from summarize import RESULTS_DIR, ROOT  # noqa: E402

OUT = ROOT / "analysis_local" / "van"
D1, D2 = OUT / "D1_kieu_implicit.xlsx", OUT / "D2_can_ngu_canh.xlsx"
FOLDS, SEEDS, RANDOM_STATE = (0, 1), (42, 43, 44), 42
N_D1, N_CHUNG, N_D2, NGUONG_NGAN = 100, 30, 80, 6
XLMR = "xlm-roberta-large"

KIEU = {   # ElSherief và cộng sự 2021 (Latent Hatred) + "khác"
    "white_grievance": ("Bất bình của nhóm đa số", "Cho rằng nhóm thiểu số đang được ưu ái, còn nhóm đa số mới là nạn nhân."),
    "incitement": ("Kích động bạo lực", "Phô trương sức mạnh, sự đoàn kết của phe mình; ca ngợi nhóm hoặc tư tưởng thù ghét."),
    "inferiority": ("Hạ thấp", "Ngụ ý một người hoặc nhóm thấp kém hơn: phi nhân hoá, ví như bệnh tật, chất độc."),
    "irony": ("Mỉa mai", "Dùng châm biếm, đùa cợt, nói ngược để công kích."),
    "stereotype": ("Khuôn mẫu, tin sai", "Gắn nhóm với đặc điểm xấu (tội phạm, lệch lạc...) hoặc lan truyền thông tin sai."),
    "threat": ("Đe doạ", "Ngụ ý sẽ gây đau đớn, tổn hại hoặc tước quyền của mục tiêu."),
    "khac": ("Khác", "Không khớp kiểu nào ở trên. Ghi lý do ngắn vào cột ghi_chu."),
}
NHOM = {   # FAID, Wang và cộng sự 2026
    "shallow": ("Nông", "Ý công kích nhận ra được ngay từ mặt chữ, không cần thêm thông tin."),
    "targeted": ("Mục tiêu ẩn", "Mục tiêu bị giấu, nhưng câu có manh mối (thời gian, địa điểm, người, sự kiện); cần kiến thức bên ngoài để biết nói tới ai."),
    "context": ("Phụ thuộc ngữ cảnh", "Câu mơ hồ, không chỉ tới sự kiện cụ thể; phải biết bối cảnh mới lộ ý công kích."),
}
MUC, XAM, LUOI, TRUC = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
XANH, CAM = "#257de0", "#f47230"


# ---------------------------------------------------------------- tiện ích
def chuan_bi_thu_muc():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ".gitignore").write_text("*\n", encoding="utf-8")


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"),) * 2
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def pt(x: float) -> str:
    return "–" if x != x else f"{100 * x:.1f}%".replace(".", ",")


def so(x: float, dau=False) -> str:
    return "–" if x != x else (f"{x:+.4f}" if dau else f"{x:.4f}").replace(".", ",")


def ti_le(k, n) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} = {pt(k / n) if n else '–'} (KTC 95%: {pt(lo)}–{pt(hi)})"


def mcnemar(b: int, c: int) -> float:
    """p hai phía, kiểm định nhị thức chính xác trên các câu 2 model đúng/sai khác nhau."""
    n = b + c
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n)


def fisher(a, b, c, d) -> float:
    """p hai phía cho bảng [[a,b],[c,d]]."""
    n, r, k = a + b + c + d, a + b, a + c
    f = lambda x: math.comb(r, x) * math.comb(n - r, k - x) / math.comb(n, k)  # noqa: E731
    p0 = f(a)
    return min(1.0, sum(f(x) for x in range(max(0, k - (n - r)), min(r, k) + 1) if f(x) <= p0 * (1 + 1e-9)))


# ---------------------------------------------------------------- đọc preds
def ten_sach(p: Path) -> str:
    """Bỏ đuôi ' (1)' mà trình duyệt / Drive thêm khi tải trùng."""
    return re.sub(r"\s*\(\d+\)$", "", p.stem)


def tim_run(context: str, chi_dinh: str | None, bat_buoc=True) -> dict[tuple[int, int], Path] | None:
    """{(fold, seed): file} cho XLM-R large, train EN-IT-NL, fold 0,1 x seed 42,43,44. Tìm cả trong thư mục con."""
    goc = RESULTS_DIR / "preds"
    tat_ca: dict[str, dict] = {}
    bo_qua: Counter = Counter()
    for p in sorted(goc.rglob("*.csv")):
        t = ten_sach(p).split("__")
        if len(t) != 7:
            bo_qua[f"tên không đúng dạng: {p.name}"] += 1
            continue
        ten = "__".join(t[:5])
        if t[3] != context or t[2] != XLMR or t[4] != "EN-IT-NL":
            bo_qua[f"cấu hình khác: {ten}"] += 1
            continue
        if not (t[5][1:].isdigit() and t[6][1:].isdigit()) or int(t[5][1:]) not in FOLDS or int(t[6][1:]) not in SEEDS:
            bo_qua[f"fold/seed khác: {ten}"] += 1
            continue
        tat_ca.setdefault(ten, {})[(int(t[5][1:]), int(t[6][1:]))] = p
    if chi_dinh:
        tat_ca = {k: v for k, v in tat_ca.items() if (k + "__").startswith(chi_dinh if "__" in chi_dinh else chi_dinh + "__")}
    du = {k: v for k, v in tat_ca.items() if len(v) == len(FOLDS) * len(SEEDS)}
    co = "--run_comment" if context == "none" else "--run_title"
    if not du:
        can = [(f, s) for f in FOLDS for s in SEEDS]
        print(f"\nChưa đủ 6 file preds của {XLMR}, context={context}. Đã tìm trong: {goc}")
        if not goc.exists():
            print("  Thư mục này không tồn tại. Kiểm tra lại chỗ chép file.")
        for k, v in tat_ca.items():
            print(f"  {k}: có {len(v)}/6, thiếu " + ", ".join(f"f{f} s{s}" for f, s in can if (f, s) not in v))
        for k, n in bo_qua.items():
            print(f"  bỏ qua {n} file, {k}")
        if not tat_ca and not bo_qua:
            print("  Không có file csv nào ở đây.")
        if bat_buoc:
            sys.exit("Dừng. Gửi các dòng trên cho Claude nếu chưa rõ (chỉ có tên file, không có bình luận).")
        return None
    if len(du) > 1:
        sys.exit(f"Có nhiều cấu hình phù hợp, chạy lại và thêm một trong các dòng sau:\n  " + "\n  ".join(f"{co} {k}" for k in du))
    ten, files = next(iter(du.items()))
    print(f"Preds context={context}: {ten}")
    return files


def so_epoch(files: dict) -> set:
    """Số epoch đọc từ results/runs (rỗng nếu không có json tương ứng)."""
    js = {ten_sach(p): p for p in (RESULTS_DIR / "runs").rglob("*.json")}
    return {json.loads(js[ten_sach(p)].read_text(encoding="utf-8")).get("epochs") for p in files.values() if ten_sach(p) in js}


def bau_da_so(files: dict) -> tuple[pd.Series, int]:
    """Nhãn đa số của 3 seed. 3 seed ra 3 nhãn khác nhau -> lấy seed 42 (có đếm)."""
    kq, hoa = {}, 0
    for f in FOLDS:
        bang = pd.concat([pd.read_csv(files[(f, s)], dtype=str, keep_default_na=False).set_index(ID_COL)["pred"].rename(s)
                          for s in SEEDS], axis=1)
        bang = bang[~bang.index.str.contains("FA")]
        if bang.isna().any().any():
            sys.exit(f"Fold {f}: 3 seed không cùng tập ID")
        for i, r in zip(bang.index, bang.to_numpy()):
            nhan, n = Counter(r).most_common(1)[0]
            if n == 1:
                nhan, hoa = r[0], hoa + 1
            kq[i] = nhan
    return pd.Series(kq), hoa


# ---------------------------------------------------------------- Excel
def ghi_sheet(wb, ten, cot, rows, rong, chon=None, gia_tri=None):
    """gia_tri: {tên cột: danh sách} -> ô chọn sẵn. Bình luận luôn ghi dạng chữ (kể cả khi bắt đầu bằng '=')."""
    from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    from openpyxl.worksheet.datavalidation import DataValidation
    ws = wb.create_sheet(ten)
    for j, c in enumerate(cot, 1):
        o = ws.cell(1, j, c)
        o.font, o.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="1757AC")
        ws.column_dimensions[get_column_letter(j)].width = rong[j - 1]
    for i, r in enumerate(rows, 2):
        for j, v in enumerate(r, 1):
            o = ws.cell(i, j)
            if isinstance(v, str) and v:
                o.value = ILLEGAL_CHARACTERS_RE.sub("", v)
                o.data_type = "s"
            elif v not in ("", None):
                o.value = v
            o.alignment = Alignment(wrap_text=True, vertical="top")
            if chon and cot[j - 1] in chon:
                o.fill = PatternFill("solid", fgColor="FFF6D6")
    for c, ds in (gia_tri or {}).items():
        dv = DataValidation(type="list", formula1='"' + ",".join(ds) + '"', allow_blank=True, showErrorMessage=True,
                            errorTitle="Nhãn không hợp lệ", error="Chọn trong danh sách.")
        ws.add_data_validation(dv)
        col = get_column_letter(cot.index(c) + 1)
        dv.add(f"{col}2:{col}{len(rows) + 1}")
    ws.freeze_panes = "A2"
    return ws


def doc_sheet(path: Path, ten: str) -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=ten, dtype=str, keep_default_na=False)


# ---------------------------------------------------------------- tao
def tao(a):
    from openpyxl import Workbook
    chuan_bi_thu_muc()
    if (D1.exists() or D2.exists()) and not a.ghi_de:
        sys.exit(f"Đã có D1/D2 trong {OUT}. Không ghi đè để khỏi mất nhãn đã gán (muốn tạo lại từ đầu: thêm --ghi_de).")
    df = load_train(langs=None)                      # giữ nguyên thứ tự dòng của train.csv
    en = df[(df["lang"] == "EN") & df["fold"].isin(FOLDS)].copy()
    en["ngan"] = en["yt_comment"].str.split().str.len() <= NGUONG_NGAN

    # D1: 30 câu chung (thứ tự dòng, fold 0) + 70 câu ngẫu nhiên từ phần còn lại của fold 0, 1
    imp = en[en["label_str"] == "yes_implicit"]
    chung = imp[imp["fold"] == 0].head(N_CHUNG)
    con_lai = imp.drop(chung.index)
    if len(chung) < N_CHUNG or len(con_lai) < N_D1 - N_CHUNG:
        sys.exit(f"Không đủ câu EN yes_implicit: fold 0 có {len(chung)}, còn lại {len(con_lai)}")
    rieng = con_lai.sample(N_D1 - N_CHUNG, random_state=RANDOM_STATE)
    d1 = pd.concat([chung, rieng])

    # D2: 80 câu không trùng D1 (đã biết câu D1 là implicit thì không còn mù)
    pool = en.drop(d1.index)
    muc_tieu = {(True, "no"): 14, (True, "yes_explicit"): 13, (True, "yes_implicit"): 13,
                (False, "no"): 13, (False, "yes_explicit"): 14, (False, "yes_implicit"): 13}
    assert sum(muc_tieu.values()) == N_D2
    chon = []
    for (ngan, nhan), n in muc_tieu.items():
        g = pool[(pool["ngan"] == ngan) & (pool["label_str"] == nhan)]
        chon.append(g.sample(min(n, len(g)), random_state=RANDOM_STATE))
    d2 = pd.concat(chon)
    for ngan in (True, False):                       # thiếu ô nào thì bù bằng nhãn khác, giữ tỉ lệ nửa ngắn nửa dài
        thieu = N_D2 // 2 - int((d2["ngan"] == ngan).sum())
        if thieu:
            g = pool.drop(d2.index)
            g = g[g["ngan"] == ngan]
            if len(g) < thieu:
                sys.exit(f"Không đủ câu {'ngắn' if ngan else 'dài'} cho D2")
            d2 = pd.concat([d2, g.sample(thieu, random_state=RANDOM_STATE)])
            print(f"!!! D2 nhóm {'<= 6 từ' if ngan else '> 6 từ'}: thiếu {thieu} câu ở một nhãn, đã bù bằng nhãn khác")
    d2 = d2.sample(frac=1, random_state=RANDOM_STATE)

    wb = Workbook()
    wb.remove(wb.active)
    rows = [[i + 1, r[ID_COL], int(r["fold"]), "chung" if i < N_CHUNG else "rieng", r["yt_comment"], "", "", ""]
            for i, (_, r) in enumerate(d1.iterrows())]
    ghi_sheet(wb, "Gan_nhan", ["stt", ID_COL, "fold", "phan", "yt_comment", "kieu", "nhom", "ghi_chu"], rows,
              [6, 20, 6, 9, 80, 20, 14, 30], {"kieu", "nhom", "ghi_chu"}, {"kieu": list(KIEU), "nhom": list(NHOM)})
    dn = [["kieu", k, t, d] for k, (t, d) in KIEU.items()] + [["nhom", k, t, d] for k, (t, d) in NHOM.items()]
    ghi_sheet(wb, "Dinh_nghia", ["cot", "gia_tri", "ten", "dinh_nghia"], dn, [10, 18, 26, 90])
    wb.save(D1)

    wb = Workbook()
    wb.remove(wb.active)
    ghi_sheet(wb, "Luot_1", ["stt", ID_COL, "yt_comment", "nhan_luot_1", "ghi_chu"],
              [[i + 1, r[ID_COL], r["yt_comment"], "", ""] for i, (_, r) in enumerate(d2.iterrows())],
              [6, 20, 90, 18, 30], {"nhan_luot_1", "ghi_chu"}, {"nhan_luot_1": HATE_CLASSES})
    wb.save(D2)

    print(f"D1: {len(d1)} câu ({N_CHUNG} chung từ fold 0 + {len(rieng)} riêng). Theo fold: {d1['fold'].value_counts().to_dict()}")
    print(f"D2: {len(d2)} câu. <= {NGUONG_NGAN} từ: {int(d2['ngan'].sum())}, dài hơn: {int((~d2['ngan']).sum())}")
    print("    (Phân bố nhãn gốc của D2 không in ra để giữ việc gán là mù.)")
    print(f"Mở 2 file trong {OUT} và gán ở các cột màu vàng.")


# ---------------------------------------------------------------- dich
HD_D1 = [   # ví dụ đều tự đặt, không lấy từ dữ liệu
    ("Nguyên tắc", "Mọi câu trong D1 đều đã có nhãn yes_implicit. Không gán lại nhãn B, chỉ chọn kieu và nhom.", ""),
    ("Nguyên tắc", "Đọc câu gốc tiếng Anh trước. Bản dịch chỉ để đỡ, máy dịch hay làm mất mỉa mai và tiếng lóng.", ""),
    ("Nguyên tắc", "Hỏi: câu này công kích bằng CÁCH nào? Khớp nhiều kiểu thì chọn kiểu mà bỏ đi là câu hết ác ý.", ""),
    ("kieu: threat", "Có ngụ ý làm hại hoặc tước quyền mục tiêu?", "Cứ diễu hành đi, rồi sẽ biết tay."),
    ("kieu: incitement", "Có khoe sức mạnh phe mình, kêu gọi phe mình, hoặc ca ngợi nhóm thù ghét?", "Chúng ta đông hơn, đến lúc đứng lên rồi."),
    ("kieu: white_grievance", "Có than nhóm đa số bị thiệt, nhóm thiểu số được ưu ái? (với dữ liệu này: người dị tính)", "Giờ làm người bình thường mới là có tội."),
    ("kieu: inferiority", "Có ví nhóm đó như bệnh, thứ dơ bẩn, hoặc kém hơn người khác?", "Mong sớm có thuốc chữa."),
    ("kieu: stereotype", "Có gán đặc điểm xấu cho cả nhóm, hoặc nêu thông tin sai về nhóm?", "Bọn họ lúc nào chẳng nhắm vào trẻ con."),
    ("kieu: irony", "Ý công kích nằm ở nói ngược, đùa cợt, khen giả?", "Ôi dũng cảm quá, tặng huy chương đi."),
    ("kieu: khac", "Không khớp kiểu nào. Ghi lý do vào ghi_chu.", ""),
    ("nhom: shallow", "Chỉ đọc câu này đã chắc chắn thấy ý công kích và biết nhắm vào ai.", "Mong sớm có thuốc chữa cho mấy người đồng tính."),
    ("nhom: targeted", "Câu có manh mối (tên, nơi, thời gian, sự kiện) và cần kiến thức ngoài để biết nhắm vào ai.", "Tháng Sáu lại tới, trốn đâu cho thoát."),
    ("nhom: context", "Câu mơ hồ, không có manh mối cụ thể; phải xem video nói gì mới rõ ý.", "Nhìn là biết rồi."),
]
HD_D2 = [
    ("Nguyên tắc", "Mỗi lượt trả lời 2 câu hỏi: (1) Có công kích người hoặc nhóm LGBTQIA+ không? (2) Nếu có, lộ liễu hay ngầm?", ""),
    ("no", "Không công kích: ủng hộ, trung lập, lạc đề, hoặc chê video/cá nhân vì lý do không liên quan tới LGBTQIA+.", "Âm thanh video này tệ quá."),
    ("yes_explicit", "Có từ miệt thị, chửi, hoặc câu nói thẳng sự ghê tởm, thù ghét. Không cần suy luận.", "Tôi ghét bọn đồng tính."),
    ("yes_implicit", "Có công kích nhưng phải suy ra: mỉa mai, ẩn ý, khuôn mẫu. Không có từ miệt thị hay lời ghét thẳng.", "Ôi dũng cảm quá, tặng huy chương đi."),
    ("Lượt 1", "Chỉ đọc comment. Không tìm video, không đoán video nói gì. Mơ hồ thì chọn nhãn hợp nhất với đúng phần chữ đang có.", "Nhìn là biết rồi. -> thường là no"),
    ("Lượt 2", "Đọc thêm title và mô tả, gán lại từ đầu. Không mở lại Lượt 1, không cố cho khớp hay cho khác.", ""),
    ("Cần ngữ cảnh", "Không tự đánh dấu. Script tự ghi khi nhãn hai lượt khác nhau.", ""),
    ("Phân vân", "Vẫn phải chọn 1 nhãn, ghi lý do vào ghi_chu. Không hỏi bạn cùng nhóm, không xem nhãn gốc.", ""),
]


def tao_may_dich(ten_model):
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError:
        sys.exit("Thiếu thư viện: pip install torch transformers sentencepiece")
    print(f"Nạp {ten_model} (lần đầu phải tải về máy, khoảng 2,5 GB với model mặc định)...", flush=True)
    nllb = "nllb" in ten_model.lower()
    tok = AutoTokenizer.from_pretrained(ten_model, **({"src_lang": "eng_Latn"} if nllb else {}))
    model = AutoModelForSeq2SeqLM.from_pretrained(ten_model).eval()
    them = {"forced_bos_token_id": tok.convert_tokens_to_ids("vie_Latn")} if nllb else {}

    @torch.no_grad()
    def dich_cau(x):
        vao = tok(x if nllb else ">>vie<< " + x, return_tensors="pt", truncation=True, max_length=256)
        ra = model.generate(**vao, num_beams=4, max_new_tokens=256, no_repeat_ngram_size=4, **them)
        return tok.batch_decode(ra, skip_special_tokens=True)[0]
    return dich_cau


def dich_van_ban(x, dich_cau, toi_da=800):
    """Bỏ link, dịch từng câu. Văn bản dài (mô tả video) chỉ dịch phần đầu."""
    x = re.sub(r"https?://\S+", "", x)
    cat = len(x) > toi_da
    cau = [c.strip() for c in re.split(r"(?<=[.!?])\s+|\n+", x[:toi_da]) if c.strip()]
    ra = [dich_cau(c) if re.search(r"[^\W\d_]", c) else c for c in cau]
    return " ".join(ra) + (" [... phần sau chưa dịch]" if cat else "")


def dich(a):
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    viec = [(D1, "Gan_nhan", {"yt_comment": "dich_comment"}), (D2, "Luot_1", {"yt_comment": "dich_comment"}),
            (D2, "Luot_2", {"yt_comment": "dich_comment", "title_va_mo_ta": "dich_title_mo_ta"})]
    if not (D1.exists() and D2.exists()):
        sys.exit("Chưa có D1/D2. Chạy lệnh tao trước.")
    for p in (D1, D2):                                # thử ghi trước, khỏi dịch xong mới báo lỗi
        try:
            p.open("r+b").close()
        except PermissionError:
            sys.exit(f"{p.name} đang mở trong Excel. Lưu, đóng file rồi chạy lại.")
    for path, hd in [(D1, HD_D1), (D2, HD_D2)]:
        wb = load_workbook(path)
        if "Huong_dan" not in wb.sheetnames:
            ghi_sheet(wb, "Huong_dan", ["muc", "huong_dan", "vi_du_tu_dat"], [list(x) for x in hd], [24, 90, 50])
            wb.save(path)
    may, nho = None, {}
    for path, sheet, cot in viec:
        wb = load_workbook(path)
        if sheet not in wb.sheetnames:
            continue
        ws = wb[sheet]
        for nguon, dich_ in cot.items():
            dau = [c.value for c in ws[1]]
            j = dau.index(dich_) + 1 if dich_ in dau else len(dau) + 1
            con = [i for i in range(2, ws.max_row + 1) if ws.cell(i, j).value in (None, "") and ws.cell(i, dau.index(nguon) + 1).value]
            if not con:
                print(f"{path.name} / {sheet} / {dich_}: đã dịch đủ")
                continue
            may = may or tao_may_dich(a.model)
            h = ws.cell(1, j, dich_)
            h.font, h.fill = Font(bold=True, color="FFFFFF"), PatternFill("solid", fgColor="666666")
            ws.column_dimensions[get_column_letter(j)].width = 60
            for k, i in enumerate(con, 1):
                x = str(ws.cell(i, dau.index(nguon) + 1).value)
                if x not in nho:
                    nho[x] = dich_van_ban(x, may)
                o = ws.cell(i, j)
                o.value = nho[x] or "(không có chữ để dịch)"
                o.data_type = "s"
                o.alignment = Alignment(wrap_text=True, vertical="top")
                if k % 10 == 0 or k == len(con):      # lưu dần: ngắt giữa chừng thì chạy lại sẽ dịch tiếp
                    wb.save(path)
                    print(f"{path.name} / {sheet} / {dich_}: {k}/{len(con)}", flush=True)
    print("Xong. Bản dịch ở cột cuối, cách gán ở sheet Huong_dan.")


# ---------------------------------------------------------------- luot2
def luot2(a):
    from openpyxl import load_workbook
    wb = load_workbook(D2)
    if "Luot_2" in wb.sheetnames:
        sys.exit("Đã có sheet Luot_2, không tạo lại để khỏi mất nhãn.")
    l1 = doc_sheet(D2, "Luot_1")
    thieu = (~l1["nhan_luot_1"].isin(HATE_CLASSES)).sum()
    if thieu:
        sys.exit(f"Lượt 1 còn {thieu} câu chưa gán. Gán xong mới mở Lượt 2, để Lượt 1 không bị ảnh hưởng bởi title.")
    df = load_train(langs=None).set_index(ID_COL).loc[l1[ID_COL]].reset_index()
    df = df.sample(frac=1, random_state=RANDOM_STATE + 1)          # đổi thứ tự, không hiện nhãn lượt 1
    ghi_sheet(wb, "Luot_2", ["stt", ID_COL, "yt_comment", "title_va_mo_ta", "nhan_luot_2", "ghi_chu"],
              [[i + 1, r[ID_COL], r["yt_comment"], r["ctx_title_desc"], "", ""] for i, (_, r) in enumerate(df.iterrows())],
              [6, 20, 60, 70, 18, 30], {"nhan_luot_2", "ghi_chu"}, {"nhan_luot_2": HATE_CLASSES})
    wb.active = wb.sheetnames.index("Luot_2")
    wb.save(D2)
    print("Đã thêm sheet Luot_2 vào D2. Không sửa lại Lượt 1 nữa.")


# ---------------------------------------------------------------- kiemtra
def kiem_tra(in_ra=True) -> tuple[bool, bool]:
    ok = []
    from openpyxl import load_workbook
    for path, sheet, cot in [(D1, "Gan_nhan", {"kieu": KIEU, "nhom": NHOM}), (D2, "Luot_1", {"nhan_luot_1": HATE_CLASSES}),
                             (D2, "Luot_2", {"nhan_luot_2": HATE_CLASSES})]:
        if not path.exists() or sheet not in load_workbook(path, read_only=True).sheetnames:
            ok.append(False)
            if in_ra:
                print(f"{path.name} / {sheet}: chưa có")
            continue
        d = doc_sheet(path, sheet)
        n_dung = N_D1 if path == D1 else N_D2
        tot = len(d) == n_dung and d[ID_COL].is_unique
        if not tot and in_ra:
            print(f"{path.name} / {sheet}: có {len(d)} dòng, cần đúng {n_dung} ID khác nhau")
        for c, hop_le in cot.items():
            xau = d[~d[c].isin(list(hop_le))]
            tot &= xau.empty
            if in_ra:
                print(f"{path.name} / {sheet} / {c}: " + ("đủ" if xau.empty else
                      f"còn {len(xau)} ô trống hoặc sai, stt: {', '.join(xau['stt'].head(15))}"))
        ok.append(tot)
    return ok[0], ok[1] and ok[2]


# ---------------------------------------------------------------- biểu đồ
def _ve(ten_file, tieu_de, phu_de, nhan, nhom_cot, ten_truc, ghi, khoang=None, cao=None, phan_tram=True):
    """Cột ngang. nhom_cot: [(tên chuỗi, màu, giá trị)], ghi: nhãn số cùng hình dạng."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 13})
    import logging
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    k = len(nhom_cot)
    fig, ax = plt.subplots(figsize=(10, cao or max(3.2, 1.5 + len(nhan) * .62 * max(1, k * .72))), facecolor="white")
    h = .56 / k if k == 1 else .72 / k
    for s, (ten, mau, gt) in enumerate(nhom_cot):
        y = [i + (s - (k - 1) / 2) * (h + .03) for i in range(len(nhan))]
        ax.barh(y, gt, height=h, color=mau, label=ten, zorder=2)
        for i, (yy, v) in enumerate(zip(y, gt)):
            cuoi = v
            if khoang:
                lo, hi = khoang[s][i]
                if lo == lo:
                    ax.plot([lo, hi], [yy, yy], color=MUC, lw=1.3, zorder=3)
                    cuoi = hi
            ax.text(cuoi + .012, yy, ghi[s][i], va="center", color=MUC, fontsize=12)
    ax.set_yticks(range(len(nhan)), nhan, color=MUC)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.22)
    ax.set_xticks([0, .25, .5, .75, 1])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0%}" if phan_tram else f"{v:g}".replace(".", ",")))
    ax.tick_params(axis="both", length=0, labelcolor=XAM)
    ax.tick_params(axis="y", labelcolor=MUC)
    ax.grid(axis="x", color=LUOI, lw=.8, zorder=0)
    for c in ("top", "right", "bottom"):
        ax.spines[c].set_visible(False)
    ax.spines["left"].set_color(TRUC)
    ax.set_xlabel(ten_truc, color=XAM)
    if k > 1:
        ax.legend(loc="upper left", bbox_to_anchor=(0, -.2 if len(nhan) > 2 else -.28), ncol=k, frameon=False)
    fig.suptitle(tieu_de, x=.02, ha="left", fontsize=17, fontweight="bold", color=MUC)
    fig.text(.02, 1 - .62 / fig.get_figheight(), phu_de, ha="left", va="top", color=XAM, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 1 - .8 / fig.get_figheight()))
    (OUT / "hinh").mkdir(exist_ok=True)
    fig.savefig(OUT / "hinh" / ten_file, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------- phantich
def phan_tich_d1(goc, pred, hoa, md):
    d = doc_sheet(D1, "Gan_nhan").set_index(ID_COL)
    d["gold"], d["pred"] = goc.loc[d.index, "label_str"], pred.loc[d.index]
    assert (d["gold"] == "yes_implicit").all(), "D1 có ID không phải yes_implicit"
    d["bat"] = d["pred"] == "yes_implicit"
    md += ["## A1. Recall theo kiểu implicit (XLM-R chỉ comment, đa số 3 seed)", "",
           f"Chung cả {len(d)} câu: {ti_le(int(d['bat'].sum()), len(d))}. Câu hoà 3 seed trong toàn bộ fold 0, 1: {hoa} (lấy seed 42).", ""]
    for cot, bang, ten in [("kieu", KIEU, "Kiểu"), ("nhom", NHOM, "Nhóm FAID")]:
        md += [f"| {ten} | Số câu | Bắt đúng | Bỏ sót | Recall | KTC 95% | Đoán thành `no` | Đoán thành `yes_explicit` |", "|---|---|---|---|---|---|---|---|"]
        t = []
        for k, (vn, _) in bang.items():
            g = d[d[cot] == k]
            n, b = len(g), int(g["bat"].sum())
            lo, hi = wilson(b, n)
            t.append((k, vn, n, b, lo, hi))
            md.append(f"| {vn} (`{k}`) | {n} | {b} | {n - b} | {pt(b / n) if n else '–'} | {f'{pt(lo)}–{pt(hi)}' if n else '–'} | "
                      f"{int((g['pred'] == 'no').sum())} | {int((g['pred'] == 'yes_explicit').sum())} |")
        md.append("")
        co = sorted([x for x in t if x[2]], key=lambda x: x[3] / x[2])
        if cot == "kieu":
            xet = [x for x in co if x[0] != "khac"]
            nhieu = max(xet, key=lambda x: x[2] - x[3])
            md.append(f"- **Bỏ sót nhiều câu nhất (số câu):** {nhieu[1]}, {nhieu[2] - nhieu[3]}/{nhieu[2]} câu.")
            du = [x for x in xet if x[2] >= 10]
            if du:
                md.append(f"- **Recall thấp nhất (chỉ xét kiểu có từ 10 câu):** {du[0][1]}, {pt(du[0][3] / du[0][2])} trên {du[0][2]} câu.")
            it = [x[1] for x in t if 0 < x[2] < 10]
            if it:
                md.append(f"- Dưới 10 câu, không nên kết luận: {', '.join(it)}.")
            md.append("")
        _ve(f"A1_recall_theo_{cot}.png", f"Recall của XLM-R theo {'kiểu implicit' if cot == 'kieu' else 'nhóm FAID'}",
            f"{len(d)} câu EN yes_implicit, fold 0–1, đa số 3 seed. Vạch đen: khoảng tin cậy 95%",
            [f"{x[1]} (n={x[2]})" for x in co], [("recall", XANH, [x[3] / x[2] for x in co])], "Tỉ lệ câu được đoán đúng là implicit",
            [[pt(x[3] / x[2]) for x in co]], [[(x[4], x[5]) for x in co]])


def phan_tich_d2(goc, pred, pred_t, hoa_t, md, ghi=()):
    from openpyxl import load_workbook
    l1 = doc_sheet(D2, "Luot_1").set_index(ID_COL)
    l2 = doc_sheet(D2, "Luot_2").set_index(ID_COL)
    assert set(l1.index) == set(l2.index), "Lượt 1 và Lượt 2 khác tập ID"
    d = pd.DataFrame({"luot_1": l1["nhan_luot_1"], "luot_2": l2["nhan_luot_2"].loc[l1.index]})
    d["gold"] = goc.loc[d.index, "label_str"]
    d["ngan"] = goc.loc[d.index, "yt_comment"].str.split().str.len() <= NGUONG_NGAN
    d["can"] = d["luot_1"] != d["luot_2"]

    a, n1 = int(d.loc[d["ngan"], "can"].sum()), int(d["ngan"].sum())
    b, n2 = int(d.loc[~d["ngan"], "can"].sum()), int((~d["ngan"]).sum())
    md += ["## A2. Câu cần ngữ cảnh", "",
           f"Cả {len(d)} câu: {ti_le(int(d['can'].sum()), len(d))}.", "",
           "| Nhóm | Cần ngữ cảnh |", "|---|---|", f"| <= {NGUONG_NGAN} từ | {ti_le(a, n1)} |", f"| > {NGUONG_NGAN} từ | {ti_le(b, n2)} |", "",
           f"- Chênh lệch (ngắn trừ dài): {100 * (a / n1 - b / n2):+.1f} điểm %. Fisher hai phía p = {so(fisher(a, n1 - a, b, n2 - b))}.", "",
           "Nhãn đổi theo hướng nào (chỉ câu cần ngữ cảnh):", "", "| Lượt 1 → Lượt 2 | Số câu |", "|---|---|"]
    doi = (d[d["can"]]["luot_1"] + " → " + d[d["can"]]["luot_2"]).value_counts()
    md += [f"| {k} | {v} |" for k, v in doi.items()] + [""]
    md += [f"- Người gán khớp nhãn gốc: lượt 1 {ti_le(int((d['luot_1'] == d['gold']).sum()), len(d))}; "
           f"lượt 2 {ti_le(int((d['luot_2'] == d['gold']).sum()), len(d))}.", ""]
    _ve("A2_can_ngu_canh_theo_do_dai.png", "Tỉ lệ câu cần ngữ cảnh theo độ dài",
        f"{len(d)} câu EN, fold 0–1. Cần ngữ cảnh = nhãn đổi sau khi đọc title và mô tả. Vạch đen: khoảng tin cậy 95%",
        [f"≤ {NGUONG_NGAN} từ (n={n1})", f"> {NGUONG_NGAN} từ (n={n2})"], [("", XANH, [a / n1, b / n2])], "Tỉ lệ câu cần ngữ cảnh",
        [[pt(a / n1), pt(b / n2)]], [[wilson(a, n1), wilson(b, n2)]])

    wb = load_workbook(D2)
    if "Ket_qua" in wb.sheetnames:
        del wb["Ket_qua"]
    ghi_sheet(wb, "Ket_qua", [ID_COL, "nhan_luot_1", "nhan_luot_2", "can_ngu_canh", "nhom_do_dai"],
              [[i, r["luot_1"], r["luot_2"], "co" if r["can"] else "khong", "<=6" if r["ngan"] else ">6"] for i, r in d.iterrows()],
              [20, 18, 18, 14, 14])
    wb.save(D2)

    if pred_t is None:
        md += ["## A3. Có và không có title", "", "**CHƯA CÓ: thiếu preds của XLM-R + title.** Có file thì chạy lại `phantich`.", ""]
        return
    d["m0"], d["m1"] = pred.loc[d.index], pred_t.loc[d.index]
    d["dung0"], d["dung1"] = d["m0"] == d["gold"], d["m1"] == d["gold"]
    md += ["## A3. XLM-R chỉ comment so với XLM-R + title (đa số 3 seed)", "", *ghi,
           f"Câu hoà 3 seed của bản + title: {hoa_t}.", "",
           "| Nhóm câu | n | Chỉ comment | + title | Chênh (điểm %) | Title sửa đúng | Title làm sai | McNemar p |", "|---|---|---|---|---|---|---|---|"]
    gt = []
    for ten, g in [("Cần ngữ cảnh", d[d["can"]]), ("Không cần", d[~d["can"]]), ("Cả 80 câu", d)]:
        n = len(g)
        if n == 0:
            md.append(f"| {ten} | 0 | – | – | – | – | – | – |")
            continue
        x, y = int(g["dung0"].sum()), int(g["dung1"].sum())
        sua, hong = int((~g["dung0"] & g["dung1"]).sum()), int((g["dung0"] & ~g["dung1"]).sum())
        md.append(f"| {ten} | {n} | {pt(x / n)} ({x}) | {pt(y / n)} ({y}) | {100 * (y - x) / n:+.1f} | {sua} | {hong} | {so(mcnemar(sua, hong))} |")
        gt.append((f"{ten} (n={n})", x / n, y / n, wilson(x, n), wilson(y, n)))
    md += ["", "Độ chính xác tính trên mẫu chia đều nhãn, không so trực tiếp với điểm cả fold.", ""]
    _ve("A3_co_va_khong_title.png", "Độ chính xác khi có và không có title", "XLM-R large, đa số 3 seed. Vạch đen: khoảng tin cậy 95%",
        [g[0] for g in gt], [("Chỉ comment", XANH, [g[1] for g in gt]), ("Comment + title", CAM, [g[2] for g in gt])], "Độ chính xác",
        [[pt(g[1]) for g in gt], [pt(g[2]) for g in gt]], [[g[3] for g in gt], [g[4] for g in gt]])


def phantich(a):
    ok1, ok2 = kiem_tra()
    if not (ok1 or ok2):
        sys.exit("Chưa file nào gán xong.")
    goc = load_train(langs=None).set_index(ID_COL)
    f0 = tim_run("none", a.run_comment)
    pred, hoa = bau_da_so(f0)
    md = ["# Số liệu giai đoạn A (chỉ có số, không có bình luận)", ""]
    if ok1:
        phan_tich_d1(goc, pred, hoa, md)
    if ok2:
        f1 = tim_run("ctx_title", a.run_title, bat_buoc=False)
        pred_t, hoa_t = bau_da_so(f1) if f1 else (None, 0)
        f2 = tim_run("none", a.run_comment_a3) if a.run_comment_a3 else f0     # bản chỉ comment dùng riêng cho A3
        pred_a3 = bau_da_so(f2)[0]
        e0, e1 = so_epoch(f2), so_epoch(f1 or {})
        in_ep = lambda e: ", ".join(map(str, sorted(e))) if e else "không rõ (thiếu file json)"  # noqa: E731
        ghi = [f"Bản chỉ comment: `{ten_sach(next(iter(f2.values()))).split('__f')[0]}`, {in_ep(e0)} epoch. "
               f"Bản title: `{ten_sach(next(iter(f1.values()))).split('__f')[0]}`, {in_ep(e1)} epoch.", ""] if f1 else []
        if f1 and e0 != e1:
            ghi += ["**CẢNH BÁO: hai bản không cùng (hoặc chưa rõ) số epoch. Chênh lệch dưới đây không chỉ do title.**", ""]
        phan_tich_d2(goc, pred_a3, pred_t, hoa_t, md, ghi)
    (OUT / "so_lieu_A.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md) + f"\nĐã ghi {OUT / 'so_lieu_A.md'} và hình trong {OUT / 'hinh'}")


# ---------------------------------------------------------------- trongso
def doc_run(exp_id, member, context="none"):
    out = {}
    for p in sorted((RESULTS_DIR / "runs").rglob(f"{exp_id}__*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        if (XLMR in r["model"] and r["context"] == context and r["train_langs"] == "EN,IT,NL" and str(r["fold"]) in "01"
                and r["seed"] in SEEDS and (member is None or r["member"] == member)):
            khoa = (int(r["fold"]), r["seed"])
            if khoa in out and out[khoa]["run_id"] != r["run_id"]:
                sys.exit(f"{exp_id}: fold {khoa[0]} seed {khoa[1]} có 2 run của 2 người. Thêm --member_ts / --member_goc.")
            out[khoa] = r
    return out


def trongso(a):
    ts, goc = doc_run(a.run_ts, a.member_ts), doc_run(a.run_goc, a.member_goc)
    chung = sorted(set(ts) & set(goc))
    print(f"Có trọng số: {len(ts)}/6 run | baseline: {len(goc)}/6 run | ghép cặp được: {len(chung)}")
    if not chung:
        ma = Counter(ten_sach(p).split("__")[0] for p in (RESULTS_DIR / "runs").rglob("*.json"))
        sys.exit(f"Không so được. Trong {RESULTS_DIR / 'runs'} đang có các mã: {dict(ma) or 'không có file json nào'}.\n"
                 f"Cần cả bản có trọng số ({a.run_ts}, chạy xong Colab mới có) và baseline ({a.run_goc}).")
    md = ["# Trọng số lớp so với baseline", "", f"`{a.run_ts}` (có trọng số) so với `{a.run_goc}` (không), {len(chung)} cặp (fold, seed).", ""]
    if len(chung) < 6:
        md += [f"**CHƯA ĐỦ: mới có {len(chung)}/6 cặp.**", ""]
    cw = lambda r: {x.get("class_weight") or "none" for x in (r[c] for c in chung)}  # noqa: E731
    if cw(ts) != {"balanced"} or cw(goc) != {"none"}:
        sys.exit(f"Nhầm cặp so sánh: {a.run_ts} có class_weight={cw(ts)}, {a.run_goc} có class_weight={cw(goc)}. "
                 f"--run_ts phải là bản balanced, --run_goc là bản none.")
    lech = [k for k in ("epochs", "lr", "max_len", "batch", "grad_accum", "warmup", "fp16", "n_train")
            if any(ts[c].get(k) != goc[c].get(k) for c in chung)]
    if lech:
        md += ["**CẢNH BÁO: hai bên còn khác nhau ở " + ", ".join(f"{k} ({goc[chung[0]].get(k)} → {ts[chung[0]].get(k)})" for k in lech)
               + ". Chênh lệch dưới đây không chỉ do trọng số lớp.**", ""]
    sap = [f"{t} f{f} s{s}" for t, r in [(a.run_ts, ts), (a.run_goc, goc)] for (f, s) in chung if r[(f, s)].get("single_class_warning")]
    if sap:
        md += [f"Run chỉ đoán 1 lớp: {', '.join(sap)}.", ""]
    md += ["| Chỉ số | Baseline | Có trọng số | Chênh trung bình | Số cặp tăng | Theo luật nhóm |", "|---|---|---|---|---|---|"]
    tb = lambda x: f"{so(x.mean())} ± {so(x.std(ddof=1))}"  # noqa: E731
    for m, ten in [("macro_f1", "Macro-F1"), ("f1_yes_implicit", "F1 implicit"), ("f1_yes_explicit", "F1 explicit"), ("f1_no", "F1 no"),
                   ("macro_f1_EN", "Macro-F1 EN"), ("macro_f1_IT", "Macro-F1 IT"), ("macro_f1_NL", "Macro-F1 NL")]:
        x, y = pd.Series([goc[c][m] for c in chung]), pd.Series([ts[c][m] for c in chung])
        c, nguong = (y - x).mean(), max(x.std(ddof=1), y.std(ddof=1))
        kl = ("tăng" if c > 0 else "giảm") if abs(c) > nguong else "chưa rõ (chênh ≤ độ lệch chuẩn)"
        md.append(f"| {ten} | {tb(x)} | {tb(y)} | {so(c, True)} | {int((y > x).sum())}/{len(chung)} | {kl} |")
    md += ["", "Từng cặp:", "", "| Fold | Seed | Macro-F1 baseline | Macro-F1 trọng số | Implicit baseline | Implicit trọng số |", "|---|---|---|---|---|---|"]
    md += [f"| {f} | {s} | {so(goc[(f, s)]['macro_f1'])} | {so(ts[(f, s)]['macro_f1'])} | {so(goc[(f, s)]['f1_yes_implicit'])} | "
           f"{so(ts[(f, s)]['f1_yes_implicit'])} |" for f, s in chung]
    chuan_bi_thu_muc()
    (OUT / "so_lieu_B.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    ms = [("macro_f1", "Macro-F1"), ("f1_no", "F1 no"), ("f1_yes_explicit", "F1 explicit"), ("f1_yes_implicit", "F1 implicit")]
    cot = []
    for ten, mau, r in [("Baseline", XANH, goc), ("Có trọng số lớp", CAM, ts)]:
        v = [pd.Series([r[c][m] for c in chung]) for m, _ in ms]
        cot.append((ten, mau, [x.mean() for x in v], [(x.mean() - x.std(ddof=1), x.mean() + x.std(ddof=1)) for x in v]))
    _ve("B_trong_so_lop.png", "Trọng số lớp so với baseline", f"XLM-R large, chỉ comment, {len(chung)} run mỗi bên. Vạch đen: ± độ lệch chuẩn",
        [t for _, t in ms], [c[:3] for c in cot], "Điểm F1", [[f"{x:.3f}".replace(".", ",") for x in c[2]] for c in cot], [c[3] for c in cot], phan_tram=False)
    print("\n".join(md) + f"\n\nĐã ghi {OUT / 'so_lieu_B.md'}")


# ---------------------------------------------------------------- nop
def nop(a):
    from openpyxl import Workbook, load_workbook
    kiem_tra()
    dich = OUT / "nop_IE403_results"
    dich.mkdir(parents=True, exist_ok=True)
    for path in (D1, D2):
        if not path.exists():
            continue
        wb = Workbook()
        wb.remove(wb.active)
        for ten in load_workbook(path, read_only=True).sheetnames:
            if ten == "Huong_dan":
                continue
            d = doc_sheet(path, ten)
            d = d.drop(columns=[c for c in ("yt_comment", "title_va_mo_ta", "ghi_chu", "dich_comment", "dich_title_mo_ta") if c in d])
            ghi_sheet(wb, ten, list(d.columns), d.values.tolist(), [22] * len(d.columns))
        wb.save(dich / path.name)
    import shutil
    for p in [OUT / "so_lieu_A.md", OUT / "so_lieu_B.md", *(OUT / "hinh").glob("*.png")]:
        if p.exists():
            shutil.copy(p, dich / p.name)
    print(f"Bản nộp (không có bình luận, title, ghi chú): {dich}\nKéo các file trong đó lên Drive IE403_results.")


def main():
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="lenh", required=True)
    p = sp.add_parser("tao")
    p.add_argument("--ghi_de", action="store_true")
    p = sp.add_parser("dich")
    p.add_argument("--model", default="facebook/nllb-200-distilled-600M", help="nhẹ hơn (~300 MB): Helsinki-NLP/opus-mt-en-vi")
    sp.add_parser("luot2")
    sp.add_parser("kiemtra")
    p = sp.add_parser("phantich")
    p.add_argument("--run_comment", help="ví dụ E1__tho__xlm-roberta-large__none")
    p.add_argument("--run_comment_a3", help="bản chỉ comment dùng riêng cho phần so với title (cùng số epoch với bản title)")
    p.add_argument("--run_title", help="ví dụ E2__vy__xlm-roberta-large__ctx_title")
    p = sp.add_parser("trongso")
    p.add_argument("--run_ts", required=True)
    p.add_argument("--run_goc", required=True)
    p.add_argument("--member_ts")
    p.add_argument("--member_goc")
    sp.add_parser("nop")
    a = ap.parse_args()
    {"tao": tao, "dich": dich, "luot2": luot2, "kiemtra": lambda _: kiem_tra(), "phantich": phantich, "trongso": trongso, "nop": nop}[a.lenh](a)


if __name__ == "__main__":
    main()