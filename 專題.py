from ultralytics import YOLO

def main():
    model = YOLO("yolov8s.pt")

    results = model.train(
        data="C:/yolo_data/data.yaml",
        epochs=100,
        imgsz=1024,    #1024/960
        fliplr=0.85,  #85% 的機率將圖片左右水平翻轉
        flipud=0.2,  #20% 的機率進行上下垂直翻轉
        degrees=30.0,#隨機旋轉正負 30 度
        scale=0.7,   #隨機縮放正負 70%
        hsv_h=0.051, #隨機調整色調、飽和度與明暗度
        hsv_s=0.59,
        hsv_v=0.7,
        mosaic=0.1,  #關閉馬賽克增強
        mixup=0.5,   #將兩張圖片半透明疊合在一起訓練
    )

    print("🎉 訓練完成！")

if __name__ == "__main__":
    main()