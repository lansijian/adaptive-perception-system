import os

def replace_spaces_with_underscores(folder_path):
    # 遍历文件夹中的所有文件
    for filename in os.listdir(folder_path):
        # 检查文件名中是否包含空格
        if ' ' in filename:
            # 构建新的文件名，将空格替换为下划线
            new_filename = filename.replace(' ', '_')
            # 构建完整的文件路径
            old_file_path = os.path.join(folder_path, filename)
            new_file_path = os.path.join(folder_path, new_filename)
            # 重命名文件
            os.rename(old_file_path, new_file_path)
            print(f"重命名文件: {filename} -> {new_filename}")

# 指定文件夹路径
folder_path = 'rubbish2024/Mydataset/original_dataset'
replace_spaces_with_underscores(folder_path)
