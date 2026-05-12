import os
import shutil

base_path = 'tomato_dataset/tomato-flower/train'
images_path = os.path.join(base_path, 'images')
labels_path = os.path.join(base_path, 'labels')

classes = ['Bud', 'Anthesis', 'Post-Anthesis']

# Create folders
for cls in classes:
    os.makedirs(os.path.join(images_path, cls), exist_ok=True)

print("Organizing images into class folders...")

count = 0
for label_file in os.listdir(labels_path):
    if label_file.endswith('.txt'):
        label_full_path = os.path.join(labels_path, label_file)
        
        # Determine class from label file
        try:
            with open(label_full_path, 'r') as f:
                line = f.readline()
                if not line: continue
                class_id = int(line.split()[0])
                if class_id >= len(classes): continue
                
                class_name = classes[class_id]
                
                # Find corresponding image
                image_name = label_file.replace('.txt', '.jpg')
                image_source = os.path.join(images_path, image_name)
                image_dest = os.path.join(images_path, class_name, image_name)
                
                if os.path.exists(image_source):
                    shutil.move(image_source, image_dest)
                    count += 1
        except Exception as e:
            print(f"Error processing {label_file}: {e}")

print(f"Successfully organized {count} images.")
