"""预测单张图片的天气类别。"""

import argparse
from pathlib import Path

import joblib
from img2vec_pytorch import Img2Vec
from PIL import Image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, nargs="?", default=Path("mytest/photo9.png"),
                        help="待预测的图片路径（默认 mytest/photo9.png）")
    parser.add_argument("--model", type=Path, default=Path("weather_model.pkl"),
                        help="本项目训练生成的模型路径")
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"找不到模型文件：{args.model}，请先运行 train.py。")
    try:
        with Image.open(args.image) as image:
            rgb = image.convert("RGB")
    except (OSError, Image.DecompressionBombError) as error:
        parser.error(f"无法读取图片：{args.image}（{error}）")

    saved = joblib.load(args.model)
    vector = Img2Vec().get_vec(rgb)
    index = saved["model"].predict([vector])[0]
    print(f"预测结果：{saved['classes'][index]}")


if __name__ == "__main__":
    main()
