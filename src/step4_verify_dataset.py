# step4_verify_dataset.py — corrected version
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s',
                    datefmt='%H:%M:%S')

YOLO_ROOT   = r"C:\Users\Thiviru\Desktop\ML\Edge AI\Coursework\data\slp_yolo"
IMG_EXTS    = {'.png', '.jpg', '.jpeg', '.bmp', '.tiff'}

logging.info(f"Dataset root: {YOLO_ROOT}")

total_ok = total_orphan_lbl = total_orphan_img = 0

for split in ("train", "val"):
    img_dir = os.path.join(YOLO_ROOT, split, "images")
    lbl_dir = os.path.join(YOLO_ROOT, split, "labels")

    # Collect images (any supported extension)
    img_files = {os.path.splitext(f)[0]
                 for f in os.listdir(img_dir)
                 if os.path.splitext(f)[1].lower() in IMG_EXTS} \
                 if os.path.exists(img_dir) else set()

    # Collect labels
    lbl_files = {os.path.splitext(f)[0]
                 for f in os.listdir(lbl_dir)
                 if f.endswith('.txt')} \
                 if os.path.exists(lbl_dir) else set()

    matched        = img_files & lbl_files
    orphan_labels  = lbl_files - img_files   # labels with no image
    orphan_images  = img_files - lbl_files   # images with no label

    logging.info(f"  [{split}] Images: {len(img_files)} | Labels: {len(lbl_files)} | "
                 f"Matched pairs: {len(matched)}")

    if orphan_labels:
        logging.warning(f"  [{split}] {len(orphan_labels)} labels have NO image!")
        # Show first 3 examples
        for ex in list(orphan_labels)[:3]:
            logging.warning(f"    e.g. missing image for: {ex}.txt")
    if orphan_images:
        logging.warning(f"  [{split}] {len(orphan_images)} images have NO label!")
    if not orphan_labels and not orphan_images:
        logging.info(f"  [{split}] All pairs matched perfectly!")

    total_ok        += len(matched)
    total_orphan_lbl += len(orphan_labels)
    total_orphan_img += len(orphan_images)

print()
logging.info(f"TOTAL matched pairs : {total_ok}")
logging.info(f"TOTAL orphan labels : {total_orphan_lbl}")
logging.info(f"TOTAL orphan images : {total_orphan_img}")

if total_orphan_lbl == 0 and total_orphan_img == 0:
    logging.info(" Dataset is clean and ready for step5_train_yolo.py!")
else:
    logging.warning("⚠ Fix mismatches before training.")