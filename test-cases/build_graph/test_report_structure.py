import unittest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from build_graph.parsing.report_structure import parse_structure, structured_rows

HEADER = "CÔNG TY CỔ PHẦN ABC\nBáo cáo tài chính"


def page(number: int, *blocks: str) -> str:
    return f"===== PAGE {number} =====\n" + "\n\n".join([HEADER, *blocks]) + "\n"


BALANCE = (
    "<table><tr><td>TÀI SẢN</td><td>Mã số</td><td>Thuyết minh</td><td>31/12/2024</td><td>01/01/2024</td></tr>"
    "<tr><td>TỔNG CỘNG TÀI SẢN</td><td>270</td><td></td><td>1.000</td><td>900</td></tr></table>"
)
LIABILITIES = (
    "<table><tr><td>NGUỒN VỐN</td><td>Mã số</td><td>Thuyết minh</td><td>31/12/2024</td><td>01/01/2024</td></tr>"
    "<tr><td>TỔNG CỘNG NGUỒN VỐN</td><td>440</td><td></td><td>1.000</td><td>900</td></tr></table>"
)
SOURCE = "".join(
    [
        page(1, "THÔNG TIN CHUNG", "Công ty hoạt động trong lĩnh vực sản xuất."),
        page(2, "BẢNG CÂN ĐỐI KẾ TOÁN", "Tại ngày 31 tháng 12 năm 2024", BALANCE),
        page(3, "BẢNG CÂN ĐỐI KẾ TOÁN (tiếp theo)", LIABILITIES),
        page(4, "BÁO CÁO KẾT QUẢ HOẠT ĐỘNG KINH DOANH", "<table><tr><td>Doanh thu</td><td>10</td><td>5</td><td>7</td></tr></table>"),
        page(5, "BÁO CÁO LƯU CHUYỂN TIỀN TỆ", "<table><tr><td>Lưu chuyển</td><td>20</td><td>5</td><td>7</td></tr></table>"),
        page(6, "THUYẾT MINH BÁO CÁO TÀI CHÍNH", "I. Đặc điểm hoạt động", "1. Hình thức sở hữu vốn", "Cổ phần."),
    ]
)


class ReportStructureTests(unittest.TestCase):
    def setUp(self) -> None:
        self.result = parse_structure(SOURCE)

    def test_statements_follow_page_headings(self) -> None:
        statements = [section["statement"] for section in self.result["sections"]]
        self.assertEqual(
            statements,
            ["general", "balance_sheet", "income_statement", "cash_flow", "notes"],
        )

    def test_balance_sheet_spans_continuation_pages(self) -> None:
        balance = next(s for s in self.result["sections"] if s["statement"] == "balance_sheet")
        self.assertEqual((balance["page_start"], balance["page_end"]), (2, 3))

    def test_note_item_becomes_subsection(self) -> None:
        notes = next(s for s in self.result["sections"] if s["statement"] == "notes")
        self.assertEqual([sub["note_no"] for sub in notes["subsections"]], ["1"])

    def test_balance_check_passes(self) -> None:
        self.assertEqual(self.result["quality"]["warnings"], [])

    def test_structured_rows_find_code_in_any_column(self) -> None:
        rows = structured_rows(
            [["TỔNG CỘNG TÀI SẢN", "270", "", "1.000"], ["270", "TỔNG", "1"], ["151 1. Chi phí", "5", "6"]]
        )
        self.assertEqual([row["code"] for row in rows], ["270", "270", "151"])
        self.assertEqual(rows[2]["label"], "1. Chi phí")


if __name__ == "__main__":
    unittest.main()
