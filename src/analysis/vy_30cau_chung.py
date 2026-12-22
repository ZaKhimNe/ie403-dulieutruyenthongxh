"""Vy – Giai đoạn A, việc 2: lấy 30 câu chung và tạo file gán nhãn mù.

30 câu chung = 30 câu EN có nhãn yes_implicit ĐẦU TIÊN theo thứ tự dòng trong data/processed/train.csv,
thuộc phần val của fold 0 (fold == 0 trong data/folds.csv).

Ra:
- results/members/vy/tables/A2_30cau_chung_ids.csv  (chỉ ID, để đối chiếu với Vân — không có câu)
- annotations/A2_30cau_chung_Vy.xlsx        (có câu + tiêu đề, bị .gitignore; Vy tự gán, KHÔNG xem nhãn người khác)

Chạy: python src/analysis/vy_30cau_chung.py   (không ghi đè file xlsx đã có, thêm --force để ghi đè)
"""
from __future__ import annotations

import argparse

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

from vy_common import ANNOT, TABLES, load_train

LATENT_HATRED = [  # ElSherief et al. 2021, 6 kiểu implicit + "khác"
    ("white_grievance", "Than phiền của nhóm đa số: coi người dị tính/đa số là nạn nhân, LGBTQIA+ được ưu ái, 'đặc quyền'."),
    ("incitement", "Đề cao sức mạnh/đoàn kết của nhóm mình, tôn vinh nhóm, tư tưởng, nhân vật thù ghét."),
    ("inferiority", "Coi nhóm là thấp kém: bệnh hoạn, lệch lạc, ghê tởm, phi nhân hoá, không xứng có quyền như người khác."),
    ("irony", "Mỉa mai, châm biếm, đùa cợt để hạ thấp nhóm (nghĩa thật ngược với nghĩa bề mặt)."),
    ("stereotypes", "Gán cho cả nhóm đặc điểm tiêu cực, hoặc thông tin sai lệch ('chỉ là giai đoạn', 'tuyên truyền')."),
    ("threatening", "Đe doạ gây hại, trừng phạt, tước quyền ('nên bị cấm', 'sẽ trả giá', doạ Chúa trừng phạt)."),
    ("khac", "Không thuộc 6 kiểu trên (ghi rõ ở cột ghi chú)."),
]
FAID = [  # Wang et al. 2026 (arXiv 2608.27462), mục 3.2.1
    ("shallow", "Ý thù ghét nhận ra ngay trên bề mặt câu (định kiến quen thuộc, gắn thẳng nhóm với điều xấu)."),
    ("targeted", "Có manh mối thời gian, nơi chốn, người, sự kiện; cần KIẾN THỨC nền (sự kiện, nhân vật, ám chỉ) "
                 "để hiểu đang nhắm vào ai."),
    ("context", "Nghĩa mơ hồ, có thể vô hại; cần NGỮ CẢNH (video, tình huống, meme) và suy luận mới thấy ý xấu "
                "(hay gặp ở mỉa mai)."),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    df = load_train(langs=None)                       # giữ thứ tự dòng của train.csv
    sel = df[(df["lang"] == "EN") & (df["label_str"] == "yes_implicit") & (df["fold"] == 0)].head(30)
    assert len(sel) == 30
    sel[["StereoQueerEval_id", "video_id"]].assign(stt=range(1, 31)).to_csv(
        TABLES / "A2_30cau_chung_ids.csv", index=False, encoding="utf-8")
    print("30 ID:", ", ".join(sel["StereoQueerEval_id"]))

    out = ANNOT / "A2_30cau_chung_Vy.xlsx"
    if out.exists() and not a.force:
        print(f"Đã có {out.name}, không ghi đè (dùng --force).")
        return
    wb = Workbook()
    ws = wb.active
    ws.title = "gan_nhan"
    head = ["stt", "StereoQueerEval_id", "yt_comment", "ctx_title_desc", "kieu_latent_hatred", "nhom_FAID", "ghi_chu"]
    ws.append(head)
    for i, r in enumerate(sel.itertuples(), 1):
        ws.append([i, r.StereoQueerEval_id, r.yt_comment, r.ctx_title_desc, None, None, None])
    for c in ws[1]:
        c.font = Font(bold=True)
    for col, w in zip("ABCDEFG", [5, 20, 70, 50, 22, 18, 30]):
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    dv = DataValidation(type="list", formula1='"' + ",".join(k for k, _ in LATENT_HATRED) + '"', allow_blank=True)
    ws.add_data_validation(dv)
    dv.add("E2:E31")
    dv2 = DataValidation(type="list", formula1='"' + ",".join(k for k, _ in FAID) + '"', allow_blank=True)
    ws.add_data_validation(dv2)
    dv2.add("F2:F31")
    ws.freeze_panes = "C2"

    d = wb.create_sheet("dinh_nghia")
    d.append(["Latent Hatred (ElSherief 2021)", "Mô tả ngắn"])
    for k, v in LATENT_HATRED:
        d.append([k, v])
    d.append([])
    d.append(["FAID (Wang 2026)", "Mô tả ngắn (cột F)"])
    for k, v in FAID:
        d.append([k, v])
    d.append(["Lưu ý", "Gán độc lập, không xem bài của Vân. File này có bình luận thật: không đưa lên công cụ online, "
                       "không commit (đã bị .gitignore)."])
    d.column_dimensions["A"].width = 32
    d.column_dimensions["B"].width = 100
    wb.save(out)
    print(f"Đã tạo {out}")


if __name__ == "__main__":
    main()
