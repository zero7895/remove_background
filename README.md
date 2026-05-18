# AI 去背工具

這是一個可直接批次執行的本地去背專案，會讀取 `input_files/` 的圖片，輸出透明 PNG 到 `output_files/`。

## 功能重點

- 支援批次格式：`jpg`、`jpeg`、`png`、`webp`
- 不縮圖、不裁切，保留原始尺寸與比例
- 主要針對黑底素材最佳化（貼圖、人像、文字、符號）
- 提供三種模式：`black`、`ai`、`hybrid / hybrid-safe`、`hybrid-clean`
- 固定輸出檔名格式：`img_YYYYMMDD_HHMMSS_<2 random chars>.png`

## 專案結構

```text
.
├── remove_bg.py
├── requirements.txt
├── README.md
├── input_files/
└── output_files/
```

## 環境需求

- Python 3.11+
- macOS（支援 Apple Silicon）

## 安裝

### Conda（推薦，穩定優先）

建議先用乾淨的 conda 環境再安裝套件，避免和系統 Python 或其他專案衝突。

```bash
conda create -n remove-bg python=3.11 -y
conda activate remove-bg
python -m pip install --upgrade pip
pip install -r requirements.txt
```

安裝完成後，先驗證環境：

```bash
python -V
python -c "import PIL, numpy, rembg, onnxruntime; print('OK')"
python remove_bg.py --help
```

### venv（可選）

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 使用方式

1. 把要處理的圖片放到 `input_files/`
2. 執行推薦指令（已驗證適合你的素材，兼顧去背與文字保留）：

```bash
python remove_bg.py --mode hybrid-safe --model birefnet-general --fg-threshold 240 --bg-threshold 10 --erode-size 2 --black-threshold 22 --black-softness 16 --black-sat-threshold 26 --black-adaptive-boost 6 --outline-white-threshold 235 --detail-edge-threshold 10 --detail-chroma-threshold 16 --detail-contrast-threshold 8 --text-core-alpha-floor 252 --text-preserve-alpha-floor 252 --edge-smooth-radius 1.2 --edge-despike-strength 0.55
```

3. 到 `output_files/` 查看結果

若你遇到「不是背景的圖案和文字被去除」，可改用更保守模式：

```bash
python remove_bg.py --mode hybrid-safe --model birefnet-general --fg-threshold 240 --bg-threshold 10 --erode-size 2 --black-threshold 34 --black-softness 26 --black-sat-threshold 52 --black-adaptive-boost 16 --outline-white-threshold 220 --detail-edge-threshold 16 --detail-chroma-threshold 24 --detail-contrast-threshold 14
```

若你遇到「邊緣黑線不平滑、刺刺感」，使用平滑版本：

```bash
python remove_bg.py --mode hybrid-safe --model birefnet-general --fg-threshold 240 --bg-threshold 10 --erode-size 2 --black-threshold 34 --black-softness 26 --black-sat-threshold 52 --black-adaptive-boost 16 --outline-white-threshold 220 --detail-edge-threshold 16 --detail-chroma-threshold 24 --detail-contrast-threshold 14 --edge-smooth-radius 1.6 --edge-despike-strength 0.72
```

## 其他常用指令

黑底快速模式：

```bash
python remove_bg.py --mode black --black-threshold 32 --black-softness 24
```

預設執行：

```bash
python remove_bg.py
```

合併九張圖檢驗結果指令（淡色隨機背景、九宮格輸出）：

```bash
python -c "from pathlib import Path; from PIL import Image; import random; files=sorted([p for p in Path('output_files').glob('*.png') if p.is_file()])[:9]; assert len(files)>=9, 'output_files 需要至少 9 張 png'; imgs=[Image.open(p).convert('RGBA') for p in files]; W=max(i.width for i in imgs); H=max(i.height for i in imgs); palette=[(244,232,255),(232,242,255),(232,250,244),(255,245,232),(255,238,242),(245,245,232),(236,240,255),(240,236,255),(236,250,250),(255,240,235),(240,255,245),(250,240,255),(238,246,255),(255,244,238)]; rng=random.Random(); bg_colors=rng.sample(palette,9) if len(palette)>=9 else [rng.choice(palette) for _ in range(9)]; canvas=Image.new('RGB',(W*3,H*3),(255,255,255)); [canvas.paste(Image.new('RGB',(W,H),bg_colors[k]),((k%3)*W,(k//3)*H)) or canvas.paste(img,((k%3)*W+(W-img.width)//2,(k//3)*H+(H-img.height)//2),img) for k,img in enumerate(imgs)]; canvas.save('output_files/nine_grid_collage_soft.png','PNG'); print('saved: output_files/nine_grid_collage_soft.png')"
```

## 參數說明（黑底品質相關）

- `--black-threshold`：越大越積極去除深色背景
- `--black-softness`：越大邊緣越柔和
- `--black-sat-threshold`：越大越容易去除低飽和暗色背景
- `--black-adaptive-boost`：依圖片邊界亮度自動補強黑底判斷
- `--outline-white-threshold`：白線圈選區判斷門檻
- `--detail-edge-threshold`：邊緣保護門檻（越低越容易保留細線文字）
- `--detail-chroma-threshold`：彩色細節保護門檻
- `--detail-contrast-threshold`：局部對比保護門檻（越低越保守）
- `--edge-smooth-radius`：邊緣平滑半徑（越大越平滑）
- `--edge-despike-strength`：邊緣去毛刺強度（越大越不刺）
- `--text-core-alpha-floor`：黑色字體核心保護透明度下限（越大越不會被挖空）
- `--text-preserve-alpha-floor`：文字筆劃保色區透明度下限（越大越接近實心）

## 執行行為

- 逐檔輸出進度 log
- 單張壞檔會略過，不中斷整批
- 不覆蓋既有輸出檔

## 注意事項

- `ai`/`hybrid` 首次執行可能較慢（會下載模型）
- 若環境安裝異常，建議使用乾淨虛擬環境重新安裝
