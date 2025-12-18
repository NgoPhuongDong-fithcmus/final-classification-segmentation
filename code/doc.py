from docx import Document
from docx.shared import Pt, Inches
from docx.enum.text import WD_ALIGN_PARAGRAPH

# Khởi tạo tài liệu
doc = Document()

# --- Cấu hình Font chữ cơ bản (Times New Roman) ---
style = doc.styles['Normal']
font = style.font
font.name = 'Times New Roman'
font.size = Pt(13)

# Hàm hỗ trợ thêm tiêu đề
def add_heading(text, level):
    heading = doc.add_heading(text, level=level)
    run = heading.runs[0]
    run.font.name = 'Times New Roman'
    run.font.color.rgb = None # Màu đen mặc định
    if level == 0:
        run.font.size = Pt(16)
        run.bold = True
        heading.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif level == 1:
        run.font.size = Pt(14)
        run.bold = True
    else:
        run.font.size = Pt(13)
        run.bold = True
        run.italic = True

# ================= NỘI DUNG CHƯƠNG 4 =================

# Tiêu đề Chương
add_heading('CHƯƠNG 4: KẾT QUẢ THỰC NGHIỆM VÀ BÀN LUẬN', 0)
doc.add_paragraph() # Khoảng trắng

# --- 4.1 Môi trường và Thiết lập ---
add_heading('4.1. Môi trường và Thiết lập thí nghiệm', 1)

add_heading('4.1.1. Dữ liệu thực nghiệm (Dataset)', 2)
p = doc.add_paragraph('Để đánh giá hiệu quả của phương pháp Mean Teacher trong bối cảnh y tế, khóa luận sử dụng bộ dữ liệu ')
p.add_run('FracAtlas').bold = True
p.add_run('. Đây là bộ dữ liệu X-quang xương chuyên dụng bao gồm cả nhãn phân lớp và mặt nạ phân đoạn.')

# Danh sách dataset
items = [
    "Nguồn gốc: Dữ liệu công khai từ Figshare/Kaggle.",
    "Tổng số lượng: 4.083 ảnh X-quang.",
    "Phân chia dữ liệu (Data Split): Để mô phỏng kịch bản bán giám sát (Semi-supervised Learning - SSL) khan hiếm nhãn, chúng tôi thiết lập như sau:",
]
for item in items:
    doc.add_paragraph(item, style='List Bullet')

# Danh sách con của Data Split
sub_items = [
    "Tập có nhãn (D_L): Sử dụng khoảng 717 ảnh có chứa vết gãy xương (Fractured) đã được gán nhãn/mặt nạ.",
    "Tập không nhãn (D_U): Sử dụng khoảng 717 ảnh không gãy xương (Non-fractured) để cân bằng dữ liệu và làm giàu thông tin nền.",
    "Tập kiểm tra (Validation/Test): 20% dữ liệu được tách riêng để đánh giá hiệu suất cuối cùng."
]
for item in sub_items:
    p = doc.add_paragraph(item, style='List Bullet 2')

# Note về cân bằng dữ liệu
p = doc.add_paragraph()
run = p.add_run("Tiền xử lý đặc biệt (Data Balancing): ")
run.bold = True
p.add_run("Do sự mất cân bằng nghiêm trọng giữa số lượng ảnh gãy và không gãy (tỷ lệ 1:5), chúng tôi đã áp dụng kỹ thuật cân bằng dữ liệu bằng cách lấy mẫu ngẫu nhiên (undersampling) tập ảnh không gãy để đưa tỷ lệ về 1:1, giúp mô hình tránh hiện tượng dự đoán thiên lệch (Mode Collapse).")

add_heading('4.1.2. Môi trường phần cứng và phần mềm', 2)
doc.add_paragraph('Các thí nghiệm được triển khai trên nền tảng máy tính cá nhân/đám mây với cấu hình chi tiết như sau:')

# Bảng cấu hình
table = doc.add_table(rows=1, cols=2)
table.style = 'Table Grid'
hdr_cells = table.rows[0].cells
hdr_cells[0].text = 'Thành phần'
hdr_cells[1].text = 'Thông số kỹ thuật'
# Làm đậm tiêu đề bảng
for cell in hdr_cells:
    cell.paragraphs[0].runs[0].bold = True

configs = [
    ('CPU', 'Intel Core i5/i7 hoặc tương đương'),
    ('GPU', 'NVIDIA GeForce RTX (hỗ trợ CUDA 11.8)'),
    ('RAM', '16 GB'),
    ('Ngôn ngữ lập trình', 'Python 3.8+'),
    ('Thư viện Deep Learning', 'PyTorch 2.x, Torchvision'),
    ('Thư viện xử lý ảnh', 'OpenCV, Pillow, SimpleITK')
]
for component, spec in configs:
    row_cells = table.add_row().cells
    row_cells[0].text = component
    row_cells[1].text = spec
doc.add_paragraph()

add_heading('4.1.3. Các độ đo đánh giá (Evaluation Metrics)', 2)
doc.add_paragraph('Hiệu suất của mô hình phân đoạn (U-Net) được đánh giá dựa trên mức độ trùng khớp giữa mặt nạ dự đoán (P) và mặt nạ nhãn thật (G).')

# Các công thức (dạng text)
metrics = [
    ("Dice Similarity Coefficient (DSC): Thước đo chính, đo lường sự chồng lấp giữa vùng dự đoán và vùng thực tế.", 
     "Dice(P, G) = (2 * |P ∩ G|) / (|P| + |G|)"),
    ("Hausdorff Distance 95 (HD95): Đo khoảng cách sai số lớn nhất (tại phân vị 95%) giữa đường biên dự đoán và đường biên thật. Giá trị càng nhỏ càng tốt.", 
     "Giá trị này được tính bằng thư viện medpy.")
]

for desc, formula in metrics:
    p = doc.add_paragraph(desc, style='List Bullet')
    p_formula = doc.add_paragraph(formula)
    p_formula.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_formula.runs[0].italic = True

# --- 4.2 Kết quả Phân đoạn ---
add_heading('4.2. Kết quả thực nghiệm: Bài toán Phân đoạn', 1)

add_heading('4.2.1. Kết quả định lượng', 2)
doc.add_paragraph('Bảng dưới đây trình bày kết quả thực nghiệm của mô hình Mean Teacher sau khi áp dụng các kỹ thuật tối ưu hóa (Cân bằng dữ liệu và Hàm mất mát có trọng số) tại vòng lặp 10,000.')

# Bảng kết quả
table_res = doc.add_table(rows=1, cols=3)
table_res.style = 'Table Grid'
res_hdr = table_res.rows[0].cells
res_hdr[0].text = 'Giai đoạn huấn luyện'
res_hdr[1].text = 'Dice Score (%)'
res_hdr[2].text = 'HD95 (px)'
for cell in res_hdr:
    cell.paragraphs[0].runs[0].bold = True

results = [
    ('Mô hình cơ sở (Chưa cân bằng)', '0.00', 'N/A'),
    ('Cân bằng dữ liệu (1:1)', '40.00', '13.98'),
    ('Mean Teacher + Weighted Loss (Đề xuất)', '41.67', '12.20')
]

for stage, dice, hd95 in results:
    row_cells = table_res.add_row().cells
    row_cells[0].text = stage
    row_cells[1].text = dice
    row_cells[2].text = hd95

doc.add_paragraph('Nhận xét:', style='Normal').runs[0].bold = True
comments = [
    "Ban đầu, mô hình gặp hiện tượng Mode Collapse (Dice = 0) do mất cân bằng dữ liệu nghiêm trọng.",
    "Sau khi áp dụng cân bằng dữ liệu, mô hình đã bắt đầu học được các đặc trưng vết gãy (Dice tăng lên 40%).",
    "Việc áp dụng Weighted Cross-Entropy Loss (phạt nặng việc bỏ sót vết gãy) giúp cải thiện thêm độ chính xác biên, giảm sai số HD95 xuống còn 12.20 pixel."
]
for c in comments:
    doc.add_paragraph(c, style='List Bullet')

add_heading('4.2.2. Kết quả định tính (Trực quan hóa)', 2)
doc.add_paragraph('Hình ảnh minh họa kết quả dự đoán thực tế của mô hình trên tập kiểm tra:')
doc.add_paragraph('• Viền Xanh Lá: Nhãn thật (Ground Truth) do chuyên gia đánh dấu.', style='List Bullet')
doc.add_paragraph('• Viền Đỏ: Kết quả dự đoán (Prediction) của mô hình.', style='List Bullet')
doc.add_paragraph('[CHÈN HÌNH ẢNH VISUALIZE VÀO ĐÂY]').alignment = WD_ALIGN_PARAGRAPH.CENTER
doc.add_paragraph('Hình 4.1: Trực quan hóa kết quả phân đoạn. Các vùng viền đỏ (máy dự đoán) đã xuất hiện và bám sát vào vị trí gãy xương thực tế, chứng tỏ khả năng định vị vết gãy của mô hình.', style='Caption')

# --- 4.3 Bàn luận ---
add_heading('4.3. Bàn luận và Đánh giá', 1)

add_heading('4.3.1. Phân tích hiệu quả', 2)
discussions = [
    ("Tầm quan trọng của Cân bằng dữ liệu:", "Trong y tế, các ca bệnh thường ít hơn nhiều so với ca bình thường. Thử nghiệm cho thấy nếu không xử lý mất cân bằng, mô hình SSL dù mạnh đến đâu cũng sẽ bị 'học vẹt' (dự đoán toàn bộ là nền). Kỹ thuật cân bằng 1:1 đã giải quyết triệt để vấn đề này."),
    ("Hiệu quả của Hàm mất mát có trọng số (Weighted Loss):", "Với các vết gãy nhỏ (chiếm <1% diện tích ảnh), việc tăng trọng số phạt cho lớp gãy xương lên 20 lần đã ép mô hình phải 'chú ý' kỹ hơn, giúp cải thiện độ chính xác biên."),
    ("Khả năng của Mean Teacher:", "Mô hình cho thấy sự ổn định trong quá trình huấn luyện (Loss giảm đều) và khả năng tổng quát hóa tốt trên tập kiểm tra chưa từng nhìn thấy.")
]
for title, content in discussions:
    p = doc.add_paragraph()
    p.add_run(title + " ").bold = True
    p.add_run(content)

add_heading('4.3.2. Những hạn chế còn tồn tại', 2)
limitations = [
    "Độ phân giải ảnh: Hiện tại ảnh đang được resize về 256x256 để phù hợp tài nguyên. Điều này làm mất đi các chi tiết vết nứt nhỏ như sợi tóc.",
    "Kiến trúc U-Net cơ bản: U-Net 2D có hạn chế trong việc nắm bắt bối cảnh toàn cục so với các kiến trúc mới như Transformer (Swin-Unet)."
]
for limit in limitations:
    doc.add_paragraph(limit, style='List Bullet')

# --- 4.4 Kết luận ---
add_heading('4.4. Kết luận chương', 1)
doc.add_paragraph('Chương này đã trình bày chi tiết quá trình thực nghiệm, từ thất bại ban đầu (Dice 0.0) đến thành công (Dice 41.67%) nhờ áp dụng các chiến lược xử lý dữ liệu và huấn luyện phù hợp. Kết quả chứng minh rằng phương pháp Mean Teacher kết hợp với xử lý mất cân bằng dữ liệu là một hướng đi khả thi và hiệu quả cho bài toán phân đoạn gãy xương tự động.')

# Lưu file
file_name = 'Bao_Cao_Chuong_4_FracAtlas.docx'
doc.save(file_name)
print(f"Đã tạo xong file báo cáo: {file_name}")