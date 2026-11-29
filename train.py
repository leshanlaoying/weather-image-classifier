"""从按类别整理的图片训练天气分类器。"""

import argparse
from pathlib import Path

import joblib
from img2vec_pytorch import Img2Vec
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


CLASSES = ("Cloudy", "Rain", "Shine", "Sunrise")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("Multi-class Weather Dataset"),
                        help="包含四个类别子目录的数据集路径")
    parser.add_argument("--model", type=Path, default=Path("weather_model.pkl"),
                        help="模型输出路径")
    args = parser.parse_args()

    class_dirs = [args.data_dir / name for name in CLASSES]
    missing = [str(folder) for folder in class_dirs if not folder.is_dir()]
    if missing:
        parser.error("找不到类别目录：" + ", ".join(missing))

    extractor = Img2Vec()
    features, labels = [], []
    for label, folder in enumerate(class_dirs):
        count = 0
        for path in sorted(folder.iterdir()):
            if not path.is_file():
                continue
            try:
                with Image.open(path) as image:
                    rgb = image.convert("RGB")
            except (OSError, Image.DecompressionBombError) as error:
                print(f"跳过无法读取的图片：{path}（{error}）")
                continue
            features.append(extractor.get_vec(rgb))
            labels.append(label)
            count += 1
        if count == 0:
            parser.error(f"类别目录里没有可用图片：{folder}")
        print(f"{folder.name}：{count} 张")

    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, random_state=42
    )
    if set(y_train) != set(labels):
        parser.error("训练集未覆盖全部类别，请增加样本较少的类别的图片。")

    model = LogisticRegression(max_iter=1000)
    model.fit(x_train, y_train)
    accuracy = accuracy_score(y_test, model.predict(x_test))
    print(f"总共加载图片：{len(features)}（训练集 {len(y_train)}，测试集 {len(y_test)}）")
    print(f"测试集准确率 = {accuracy:.4f}")

    args.model.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "classes": list(CLASSES)}, args.model)
    print(f"模型已保存到 {args.model}")


if __name__ == "__main__":
    main()
