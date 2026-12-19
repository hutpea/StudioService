# Studio API: hướng dẫn sử dụng

Studio là một API chạy trên máy Mal (RTX 3060 12 GB). Nó sinh **ảnh, chỉnh ảnh, mesh 3D, giọng nói và hiệu ứng âm thanh**.
Bạn gửi một request kèm tham số và nhận lại file kết quả. Code và model nằm ở `C:\Projects\StudioService`. Kiến trúc và
cách cài đặt xem trong `README.md` của thư mục đó.

> Bản này có hai chỗ giống hệt nhau: `C:\Projects\StudioService\docs\API.md` và `ChessRoguelike/docs/STUDIO_API.md`.
> Khi sửa một bản thì sửa luôn bản kia.

## 1. Địa chỉ

| Gọi từ | Base URL |
|---|---|
| Chính máy chạy Studio | `http://localhost:8810` |
| Máy khác trong LAN | `http://<địa chỉ LAN>:8810` |
| Máy khác qua Tailscale | `http://<địa chỉ hoặc tên Tailscale>:8810` |

Cổng `8800` chạy giống hệt `8810`. Studio nghe ở cả hai cổng để các script cũ vẫn chạy.

Khởi động: `cd C:\Projects\StudioService; .\start.ps1`. Lúc khởi động chưa nạp model nào. Mỗi model được nạp ở job đầu tiên
cần đến nó và được tháo ra sau 5 phút không dùng. Trên GPU lúc nào cũng chỉ có một model.

## 2. Xác thực

- Gọi từ **chính máy chạy Studio** thì **không cần key**.
- Gọi từ **máy khác** thì mọi endpoint (trừ `GET /api/health`) đều cần API key, gửi theo một trong ba cách sau:
  - header `X-API-Key: <key>`
  - header `Authorization: Bearer <key>`
  - query `?key=<key>`
- Key nằm ở dòng `api_key` trong `C:\Projects\StudioService\studio.local.toml`, phần `[server]`. Đừng chép key vào repo.
  Biến môi trường `STUDIO_API_KEY` ghi đè giá trị trong file. Đặt `api_key = ""` thì không kiểm tra key nữa.
- Thiếu key hoặc sai key thì nhận `401`.

## 3. Hai cách gọi

### a. Một request, nhận file luôn: `POST /api/run`

Server chờ job chạy xong rồi trả **chính file kết quả** trong body: PNG (image/edit), GLB (3d) hoặc WAV (tts/sfx).
Response có thêm hai header: `X-Studio-Job` là id của job, `X-Studio-Result` là kết quả dạng JSON (kích thước, thời gian...).

| Query | Ý nghĩa |
|---|---|
| `response=json` | Trả JSON của job kèm `files`: link tải tuyệt đối cho từng output. Từ máy khác, khi tải link nhớ thêm `?key=`. |
| `timeout=<giây>` | Mặc định 1800. Quá hạn thì trả `504` kèm id của job; job vẫn chạy tiếp và có thể hỏi lại theo cách b. |

### b. Gửi job rồi hỏi lại (cách cũ, các script `Tools/gen_*.py` dùng)

1. `POST /api/generate`, gửi cùng form như trên, nhận về `{"id": "...", "status": "queued"}`.
2. `GET /api/jobs/{id}`, lặp lại cho đến khi `status` là `done` hoặc `error` (khi lỗi thì xem `error`, khi xong thì xem `result`).
3. Tải file: `GET /api/jobs/{id}/image`, `/model` hoặc `/audio`.
4. `DELETE /api/jobs/{id}` để xoá (nếu không xoá, job tự bị xoá sau 24 giờ).

Tham số sai thì `POST` trả `400` ngay, kèm lý do trong `detail`.

## 4. Tham số theo task

Mọi request đều là `multipart/form-data`, chọn loại việc bằng trường `task`. File gửi lên đi qua `images` (ảnh)
hoặc `audio` (giọng mẫu).

### `task=image`: chữ thành ảnh (FLUX.2 klein 4B)
| Trường | Mặc định | |
|---|---|---|
| `prompt` | (bắt buộc) | mô tả ảnh, tiếng Anh |
| `aspect` | `1:1` | `16:9`, `3:4`, ... (từ 1:4 đến 4:1) |
| `megapixels` | `1` | 0.05-2 (1 tương đương 1024x1024) |
| `seed` | `0` | cùng seed và cùng prompt thì ra cùng ảnh |
| `steps` | `4` | 1-50 (model được huấn luyện cho 4 bước) |

Kết quả: PNG. Thời gian khoảng 17 s cho 1 MP và 9 s cho 0.25 MP, cộng thêm khoảng 30 s cho lần nạp model đầu tiên.

### `task=edit`: sửa ảnh theo chữ
Dùng các trường của `image`, thêm 1-4 ảnh tham chiếu trong `images`. Đặt `aspect=auto` để giữ tỉ lệ của ảnh đầu tiên.
Thời gian khoảng 30 s.

### `task=3d`: ảnh thành mesh (Hunyuan3D-2mini)
| Trường | Mặc định | |
|---|---|---|
| `images` | - | một ảnh vật thể. Nếu không gửi ảnh thì phải có `prompt`: Studio vẽ concept trước rồi mới dựng mesh |
| `prompt` | - | chỉ dùng khi không gửi ảnh |
| `quality` | `high` | `low` / `medium` / `high` |
| `faces` | `40000` | 1000-300000 |
| `shape_model` | `mini` | `mini` hoặc `2.1` (2.1 cần khoảng 12 GB RAM trống) |
| `seed` | `0` | |

Kết quả: GLB **chưa có texture**; texture do bước Blender CLI làm. Có thể tải ảnh concept ở `GET /api/jobs/{id}/image`.
Thời gian khoảng 80-140 s khi đi từ prompt với `quality=low`.

### `task=tts`: giọng nói (Qwen3-TTS 1.7B)
| Trường | Mặc định | |
|---|---|---|
| `text` | (bắt buộc) | tối đa 2000 ký tự |
| `language` | `Auto` | English, Chinese, Japanese, Korean, German, French, Russian, Portuguese, Spanish, Italian. **Không có tiếng Việt** |
| `voice` | - | **design**: mô tả giọng bằng chữ, ví dụ `an ancient undead lich, deep, slow and raspy male voice` |
| `speaker` | - | **custom**: giọng có sẵn: `Ryan`, `Aiden` (tiếng Anh), `Vivian`, `Serena`, `Uncle_Fu`, `Dylan`, `Eric`, `Ono_Anna`, `Sohee` |
| `instruct` | - | dùng với `speaker`: cách nói, ví dụ `Triumphant and a little smug.` |
| `audio` | - | **clone**: một đoạn giọng mẫu vài giây (file) |
| `ref_text` | - | dùng với `audio`: câu mà đoạn mẫu nói (có thì nhái giọng tốt hơn) |
| `mode` | `auto` | `design` / `custom` / `clone`. Để `auto` thì Studio tự chọn: có `audio` thì clone, có `speaker` thì custom, còn lại là design |
| `seed` | `0` | |

Kết quả: WAV 24 kHz. Mỗi câu mất 5-18 s, cộng khoảng 5 s khi đổi mode.
Muốn một nhân vật giữ đúng một giọng: tạo một câu bằng `voice`, rồi dùng chính file WAV đó làm `audio` (kèm `ref_text`)
cho mọi câu sau.

### `task=sfx`: hiệu ứng âm thanh (MOSS-SoundEffect v2.0)
| Trường | Mặc định | |
|---|---|---|
| `prompt` | (bắt buộc) | mô tả âm thanh, tiếng Anh hoặc tiếng Trung |
| `seconds` | `4` | 0.5-30 |
| `steps` | `50` | 4-200 (model card khuyên 100) |
| `cfg_scale` | `4` | 1-15 |
| `negative_prompt` | - | những gì không muốn có |
| `seed` | `0` | |

Kết quả: WAV 48 kHz mono. Mỗi tiếng mất khoảng 40-80 s, gần như không phụ thuộc độ dài.

## 5. Endpoint khác

| Endpoint | |
|---|---|
| `GET /api/health` | `status`, `queue_size`, `tasks`, model đang nạp (`loaded`), VRAM (không cần key) |
| `GET /api/tasks` | các task và tham số của chúng |
| `GET /api/backends` | trạng thái từng backend (image, mesh, voice, sfx) |
| `POST /api/unload[?backend=tên]` | tháo model khỏi GPU ngay (ví dụ trước khi mở Unity) |
| `GET /licenses/{tên}` | `flux2-klein-4b.txt`, `hunyuan3d-2.txt`, `hunyuan3d-2.1.txt`, `qwen3-tts.txt`, `moss-soundeffect-v2.txt` |

## 6. Ví dụ

### Từ chính máy chạy Studio (không cần key)

```powershell
curl.exe -X POST http://localhost:8810/api/run -F task=image -F "prompt=dark fantasy icon, a bone chess pawn" -o pawn.png
curl.exe -X POST http://localhost:8810/api/run -F task=sfx -F "prompt=a stone chess piece slams on a wooden board" -F seconds=2 -o slam.wav
```

Các script của game chỉ cần đặt base URL:
```powershell
$env:IMAGE_API_BASE = "http://localhost:8810"
python Tools/gen_icons.py --only skill_
```

### Từ máy khác (cần key)

```bash
KEY=<api_key trong studio.local.toml>
BASE=http://<studio-host>:8810          # địa chỉ LAN hoặc Tailscale

curl -H "X-API-Key: $KEY" -X POST $BASE/api/run -F task=image -F "prompt=bone chess pawn icon" -F megapixels=0.25 -o pawn.png
curl -H "X-API-Key: $KEY" -X POST $BASE/api/run -F task=edit -F "prompt=make the gem red" -F aspect=auto -F images=@pawn.png -o pawn_red.png
curl -H "X-API-Key: $KEY" -X POST $BASE/api/run -F task=3d -F "prompt=a single bone dagger, plain grey background" -F quality=low -o dagger.glb
curl -H "X-API-Key: $KEY" -X POST $BASE/api/run -F task=tts -F "text=Checkmate. The board is mine." -F "voice=old male wizard, deep and slow" -o line.wav
curl -H "X-API-Key: $KEY" -X POST $BASE/api/run -F task=tts -F "text=Your pawns are mine." -F audio=@line.wav -F "ref_text=Checkmate. The board is mine." -o line2.wav
curl -H "X-API-Key: $KEY" -X POST "$BASE/api/run?response=json" -F task=sfx -F "prompt=a sword clashes against a shield" -F seconds=2
```

```powershell
# PowerShell 7+ (Windows khác; -Form không có trong Windows PowerShell 5.1)
$h = @{ "X-API-Key" = "<key>" }
Invoke-WebRequest -Method Post -Uri http://<studio-host>:8810/api/run -Headers $h `
  -Form @{ task = "sfx"; prompt = "a sword clashes against a shield"; seconds = "2" } -OutFile clash.wav
```

```python
import requests

BASE, KEY = "http://<studio-host>:8810", "<key>"
r = requests.post(f"{BASE}/api/run", headers={"X-API-Key": KEY},
                  data={"task": "tts", "text": "Step closer, little king.", "voice": "raspy undead lich"},
                  timeout=1800)
r.raise_for_status()
open("lich.wav", "wb").write(r.content)
print(r.headers["X-Studio-Result"])

# gửi file: ảnh để edit / 3d, giọng mẫu để clone
with open("pawn.png", "rb") as f:
    r = requests.post(f"{BASE}/api/run", headers={"X-API-Key": KEY},
                      data={"task": "3d", "quality": "low"}, files=[("images", ("pawn.png", f, "image/png"))])
open("pawn.glb", "wb").write(r.content)
```

## 7. Lỗi thường gặp

| Mã | Nghĩa |
|---|---|
| `400` | tham số sai hoặc thiếu (`detail` ghi rõ lý do) |
| `401` | gọi từ máy khác mà không có key hoặc sai key |
| `404` | không có job này (job đã bị xoá sau 24 giờ hoặc đã bị `DELETE`) |
| `409` | job chưa xong hoặc không có output loại này |
| `500` | model chạy lỗi (`detail.error`; log nằm ở `C:\Projects\StudioService\server.log`) |
| `504` | `/api/run` chờ quá `timeout`; job vẫn chạy, hỏi lại ở `GET /api/jobs/{id}` |

Các job chạy lần lượt từng cái một, nên khi đang có job 3D hay SFX dài thì job sau phải xếp hàng chờ
(`queue_size` trong `/api/health`).

## 8. Giấy phép

FLUX.2 klein 4B, Qwen3-TTS và MOSS-SoundEffect dùng Apache 2.0, được phép dùng thương mại. Hunyuan3D dùng Tencent Hunyuan
3D Community License: phải ghi "Powered by Tencent Hunyuan", và giấy phép không áp dụng ở EU, UK và Hàn Quốc.
