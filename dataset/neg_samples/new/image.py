import cv2
import os

# 初始化摄像头
cap = cv2.VideoCapture(0)

# 检查摄像头是否成功打开
if not cap.isOpened():
    print("无法打开摄像头")
    exit()

# 创建一个窗口来显示摄像头画面
cv2.namedWindow("Camera", cv2.WINDOW_NORMAL)

# 用于保存图片的计数器
image_count = 0

# 创建一个文件夹来存储图片
image_folder = r"rubbish2025\Mydataset\neg_samples"
if not os.path.exists(image_folder):
    os.makedirs(image_folder)

while True:
    # 读取摄像头画面
    ret, frame = cap.read()
    
    # 检查是否成功读取画面
    if not ret:
        print("无法读取摄像头画面")
        break
    
    # 显示摄像头画面
    cv2.imshow("Camera", frame)
    
    # 检测按键
    key = cv2.waitKey(1) & 0xFF
    
    # 如果按下 'q' 键，退出循环
    if key == ord('q'):
        break
    
    # 如果按下 's' 键，保存x张图片
    if key == ord('s'):
        for i in range(1):
            # 保存图片到指定文件夹
            image_path = os.path.join(image_folder, f'b7_{image_count}.jpg')
            cv2.imwrite(image_path, frame)
            image_count += 1
            print(f'已保存图片 {image_path}')
    
# 释放摄像头并关闭窗口
cap.release()
cv2.destroyAllWindows()
