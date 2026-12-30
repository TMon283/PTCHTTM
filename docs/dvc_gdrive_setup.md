# Hướng dẫn Cấu hình DVC Remote Google Drive — Nhóm 13

- **Người phụ trách:** Trần Anh Quốc (`B24DTCN153` — Dữ liệu & Crawler)
- **Mục tiêu:** Đồng bộ dữ liệu thô đa nguồn (`data/raw/`), dữ liệu đã tiền xử lý (`data/processed/`), tập vàng (`data/gold/`) và đặc biệt là trọng số **ViSoBERT ONNX INT8** (`models/visobert_onnx/model_int8.onnx`, 133,6 MB — vượt giới hạn 100 MB của GitHub) chung cho cả 4 thành viên Nhóm 13.

---

## 1. Kiến trúc Remote trong `.dvc/config`

Hiện tại dự án hỗ trợ 2 chế độ remote DVC:
- **`localstore`** (`../.dvc_remote`): Remote cục bộ dùng để kiểm thử pipeline ngoại tuyến (`dvc push -r localstore` / `dvc pull -r localstore`) mà không cần đăng nhập Google OAuth.
- **`gdrive`** (`gdrive://<FOLDER_ID>`): Remote Google Drive chia sẻ cho cả nhóm (khuyến nghị làm default sau khi gắn `<FOLDER_ID>` của thư mục Drive Nhóm 13).

---

## 2. Thiết lập nhanh trong 3 bước

### Bước 1 — Cài đặt plugin Google Drive cho DVC
```bash
pip install "dvc[gdrive]"
```
*(Đã bổ sung `dvc-gdrive` vào `requirements.txt`.)*

### Bước 2 — Tạo thư mục dùng chung trên Google Drive
1. Tạo thư mục mới trên Google Drive, ví dụ **`PTCHTTM_Nhom13_DVC_Storage`**, chia sẻ quyền **Editor** cho cả 4 thành viên Nhóm 13.
2. Mở thư mục đó trên trình duyệt; chuỗi ký tự cuối URL chính là `<FOLDER_ID>`:
   ```text
   https://drive.google.com/drive/folders/1AbCdEfGhIjKlMnOpQrStUvWxYz
                                          └──────── FOLDER_ID ────────┘
   ```

### Bước 3 — Gắn DVC Remote bằng 1 lệnh

**Trên macOS / Linux:**
```bash
bash scripts/setup_dvc_remote.sh <FOLDER_ID>
```

**Trên Windows (PowerShell):**
```powershell
.\scripts\setup_dvc_remote.ps1 -FolderId <FOLDER_ID>
```

**Hoặc chạy trực tiếp bằng CLI:**
```bash
dvc remote add -f -d gdrive gdrive://<FOLDER_ID>
dvc remote modify gdrive gdrive_acknowledge_abuse true
```

> **Lưu ý về OAuth (từ cuối năm 2024 trở đi):** Google yêu cầu dự án Google Cloud tự cấp `client_id` / `client_secret` (Desktop App OAuth) hoặc dùng **Service Account** cho DVC Google Drive.
> ```bash
> # Cách A — OAuth Desktop App (chạy cá nhân trên máy):
> dvc remote modify --local gdrive gdrive_client_id "<CLIENT_ID>"
> dvc remote modify --local gdrive gdrive_client_secret "<CLIENT_SECRET>"
>
> # Cách B — Service Account (khuyên dùng cho nhóm & GitHub Actions CI):
> dvc remote modify gdrive gdrive_use_service_account true
> dvc remote modify --local gdrive gdrive_service_account_json_file_path /path/to/service-account.json
> ```
> *(Cờ `--local` ghi thông tin xác thực vào `.dvc/config.local`, tệp này được `.dvc/.gitignore` loại trừ tự động nên **tuyệt đối không lộ khóa lên Git**.)*

---

## 3. Đồng bộ dữ liệu & tệp mô hình ViSoBERT ONNX INT8 (>100 MB)

### Người sở hữu file `model_int8.onnx` (Trần Ngọc Linh / Hoàng Thái Minh) đẩy lên Drive:
```bash
# Đánh dấu theo dõi tệp ONNX INT8 (sinh models/visobert_onnx/model_int8.onnx.dvc)
dvc add models/visobert_onnx/model_int8.onnx
git add models/visobert_onnx/model_int8.onnx.dvc .dvc/config
git commit -m "Track ViSoBERT ONNX INT8 via DVC Google Drive"

# Đẩy toàn bộ dữ liệu + mô hình lên Google Drive chung
dvc push -r gdrive
git push origin main
```

### Các thành viên khác kéo về máy chạy ngay API ONNX:
```bash
git pull origin main
dvc pull -r gdrive
uvicorn api.main:app --port 8000
```

---

## 4. Kiểm tra trạng thái DVC cục bộ (không cần Internet)
```bash
dvc dag
dvc remote list
dvc status
```
