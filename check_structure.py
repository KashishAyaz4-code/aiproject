import os

base_path = r'c:\Users\Person\OneDrive\Desktop\AI LAB Task final\tomato_dataset\tomato-flower\train\images'
classes = ['Bud', 'Anthesis', 'Post-Anthesis']

print(f"Checking {base_path}")
for cls in classes:
    cls_path = os.path.join(base_path, cls)
    if os.path.exists(cls_path):
        files = [f for f in os.listdir(cls_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        print(f"Class {cls}: {len(files)} images")
    else:
        print(f"Class {cls}: Folder NOT FOUND")

# Check if there are still images in the root images folder
root_files = [f for f in os.listdir(base_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
print(f"Images in root folder: {len(root_files)}")
