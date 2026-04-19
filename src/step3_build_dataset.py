# step3_build_dataset.py — FINAL CORRECT VERSION
import os
import shutil
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s',
                    datefmt='%H:%M:%S')

SLP_ROOT  = r"C:\Users\Thiviru\Desktop\ML\Edge AI\Coursework\data\slp_dataset\SLP\danaLab"
YOLO_ROOT = r"C:\Users\Thiviru\Desktop\ML\Edge AI\Coursework\data\slp_yolo"
MODALITY  = "IR"

copied = missing = moved = skipped = 0

for split in ("train", "val"):
    src_lbl_dir = os.path.join(YOLO_ROOT, "labels", split)
    dst_lbl_dir = os.path.join(YOLO_ROOT, split, "labels")
    dst_img_dir = os.path.join(YOLO_ROOT, split, "images")

    os.makedirs(dst_lbl_dir, exist_ok=True)
    os.makedirs(dst_img_dir, exist_ok=True)

    if not os.path.exists(src_lbl_dir):
        logging.error(f"Source label dir not found: {src_lbl_dir}")
        continue

    label_files = [f for f in os.listdir(src_lbl_dir) if f.endswith(".txt")]
    logging.info(f"[{split}] Processing {len(label_files)} label files...")

    for lbl_file in label_files:
        # Filename format: 00001_IR_uncover_image_000001.txt
        stem  = lbl_file[:-4]          # "00001_IR_uncover_image_000001"
        parts = stem.split("_")        # ["00001","IR","uncover","image","000001"]

        if len(parts) < 5:
            logging.warning(f"Unexpected label format: {lbl_file}")
            skipped += 1
            continue

        participant = parts[0]         # "00001"
        condition   = parts[2]         # "uncover" / "cover1" / "cover2"
        frame_num   = parts[4]         # "000001"

        # Move label to correct YOLO split/labels/ location
        shutil.copy2(os.path.join(src_lbl_dir, lbl_file),
                     os.path.join(dst_lbl_dir, lbl_file))
        moved += 1

        # Source image: danaLab/00001/IR/uncover/image_000001.png
        src_img = os.path.join(SLP_ROOT, participant, MODALITY,
                               condition, f"image_{frame_num}.png")
        dst_img = os.path.join(dst_img_dir, f"{stem}.png")

        if os.path.exists(src_img):
            shutil.copy2(src_img, dst_img)
            copied += 1
        else:
            logging.warning(f"NOT FOUND: {src_img}")
            missing += 1

    logging.info(f"[{split}] Labels moved: {moved} | Images copied: {copied} | "
                 f"Missing: {missing} | Skipped: {skipped}")
    moved = copied = missing = skipped = 0

logging.info("All done! Re-run step4_verify_dataset.py to confirm.")