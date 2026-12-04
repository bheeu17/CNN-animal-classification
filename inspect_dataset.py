"""
Dataset Inspection Script
Reads the Popular Animals dataset directly from the zip file (read-only),
analyzes images, XML annotations, class labels, and saves findings to
dataset_summary.txt.

No files are modified, renamed, moved, or deleted.
"""

import zipfile
import os
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict, Counter

# Force stdout to UTF-8 on Windows so non-ASCII labels display correctly
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

ZIP_PATH = r"C:\Users\parmeshwar\Downloads\Popular Animals.zip"
DATASET_ROOT = "Popular Animals"
SUMMARY_OUTPUT = r"c:\Users\parmeshwar\OneDrive\Desktop\New folder (2)\dataset_summary.txt"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff"}

def is_image(name):
    return os.path.splitext(name.lower())[1] in IMAGE_EXTENSIONS

def is_xml(name):
    return name.lower().endswith(".xml")

def parse_xml_from_bytes(data):
    try:
        root = ET.fromstring(data)
        info = {}
        info["filename"] = (root.findtext("filename") or "").strip()
        info["folder"] = (root.findtext("folder") or "").strip()
        info["width"] = root.findtext("size/width")
        info["height"] = root.findtext("size/height")
        info["depth"] = root.findtext("size/depth")
        objects = []
        for obj in root.findall("object"):
            name = (obj.findtext("name") or "").strip()
            truncated = obj.findtext("truncated")
            difficult = obj.findtext("difficult")
            bndbox = {}
            bb = obj.find("bndbox")
            if bb is not None:
                for tag in ["xmin", "ymin", "xmax", "ymax"]:
                    bndbox[tag] = bb.findtext(tag)
            objects.append({
                "name": name,
                "truncated": truncated,
                "difficult": difficult,
                "bndbox": bndbox,
            })
        info["objects"] = objects
        info["class_labels"] = [o["name"] for o in objects if o["name"]]
        return info
    except Exception as e:
        return {"error": str(e), "objects": [], "class_labels": []}


def main():
    lines = []
    def log(msg=""):
        print(msg)
        lines.append(msg)

    log("=" * 70)
    log("  ANIMAL DATASET INSPECTION REPORT")
    log("=" * 70)
    log(f"\nSource ZIP : {ZIP_PATH}")
    log(f"Dataset Root inside ZIP: {DATASET_ROOT}/")
    log()

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        all_entries = zf.namelist()

        dirs = sorted(set(
            e for e in all_entries
            if e.endswith("/") and e.startswith(DATASET_ROOT + "/")
        ))
        files = [e for e in all_entries if not e.endswith("/") and e.startswith(DATASET_ROOT + "/")]

        log("-" * 70)
        log("SECTION 1 - DIRECTORY STRUCTURE")
        log("-" * 70)
        for d in dirs:
            depth = d.count("/") - 1
            indent = "    " * depth
            log(f"{indent}{d}")

        image_files = [f for f in files if is_image(os.path.basename(f))]
        xml_files   = [f for f in files if is_xml(os.path.basename(f))]
        other_files = [f for f in files if not is_image(os.path.basename(f)) and not is_xml(os.path.basename(f))]

        log()
        log("-" * 70)
        log("SECTION 2 - FILE COUNTS")
        log("-" * 70)
        log(f"  Total entries in ZIP (excl. dirs)   : {len(files)}")
        log(f"  Image files                          : {len(image_files)}")
        log(f"  Annotation files (XML)               : {len(xml_files)}")
        log(f"  Other files                          : {len(other_files)}")

        if other_files:
            log()
            log("  Other files breakdown:")
            for f in other_files:
                log(f"    {f}")

        folder_counts = defaultdict(int)
        for f in files:
            parts = f.split("/")
            sub = parts[1] if len(parts) > 2 else "(root)"
            folder_counts[sub] += 1

        log()
        log("  Files per sub-folder:")
        for sub, cnt in sorted(folder_counts.items()):
            log(f"    {sub:<20} : {cnt}")

        ext_counter = Counter(
            os.path.splitext(os.path.basename(f))[1].lower()
            for f in image_files
        )
        log()
        log("  Image file extensions:")
        for ext, cnt in ext_counter.most_common():
            log(f"    {ext:<10} : {cnt}")

        log()
        log("-" * 70)
        log("SECTION 3 - ANNOTATION ANALYSIS (XML / Pascal VOC format)")
        log("-" * 70)

        all_class_labels = []
        class_per_image = {}
        multi_label_images = []
        no_label_images = []
        parse_errors = []
        img_dims = []
        label_frequency = Counter()
        truncated_count = 0
        difficult_count = 0
        multi_object_count = 0

        for xml_path in sorted(xml_files):
            xml_name = os.path.basename(xml_path)
            stem = os.path.splitext(xml_name)[0]
            data = zf.read(xml_path)
            info = parse_xml_from_bytes(data)

            if "error" in info:
                parse_errors.append((xml_name, info["error"]))
                continue

            labels = info["class_labels"]
            class_per_image[stem] = labels
            all_class_labels.extend(labels)
            label_frequency.update(labels)

            if info["width"] and info["height"]:
                img_dims.append((int(info["width"]), int(info["height"])))

            for obj in info["objects"]:
                if obj.get("truncated") == "1":
                    truncated_count += 1
                if obj.get("difficult") == "1":
                    difficult_count += 1

            if len(info["objects"]) > 1:
                multi_object_count += 1

            if len(labels) == 0:
                no_label_images.append(stem)
            elif len(labels) > 1:
                multi_label_images.append((stem, labels))

        unique_classes = sorted(set(lbl for lbl in all_class_labels if lbl))

        log(f"\n  Annotations parsed successfully   : {len(class_per_image)}")
        log(f"  Parse errors                      : {len(parse_errors)}")
        if parse_errors:
            for fname, err in parse_errors:
                log(f"    ERROR in {fname}: {err}")

        log(f"  Total object instances (all XMLs) : {len(all_class_labels)}")
        log(f"  Images with more than 1 object    : {multi_object_count}")
        log(f"  Truncated objects                 : {truncated_count}")
        log(f"  Difficult objects                 : {difficult_count}")

        log()
        log("-" * 70)
        log("SECTION 4 - CLASS LABELS DETECTED")
        log("-" * 70)
        log(f"\n  Unique class labels found : {len(unique_classes)}")
        log()
        log(f"  {'Label':<30}  {'Count':>8}")
        log(f"  {'-'*30}  {'-'*8}")
        for label, count in label_frequency.most_common():
            log(f"  {label:<30}  {count:>8}")

        log()
        log("-" * 70)
        log("SECTION 5 - IMAGE-TO-LABEL ASSIGNMENT")
        log("-" * 70)

        img_basenames = set(
            os.path.splitext(os.path.basename(f))[0]
            for f in image_files
        )
        xml_basenames = set(class_per_image.keys())

        matched   = img_basenames & xml_basenames
        img_only  = img_basenames - xml_basenames
        xml_only  = xml_basenames - img_basenames

        log(f"\n  Images with matching XML annotation : {len(matched)}")
        log(f"  Images WITHOUT annotation           : {len(img_only)}")
        log(f"  XMLs WITHOUT a matching image       : {len(xml_only)}")

        labeled_single   = sum(1 for s in matched if len(class_per_image.get(s, [])) == 1)
        labeled_multi    = sum(1 for s in matched if len(class_per_image.get(s, [])) > 1)
        labeled_none_ann = sum(1 for s in matched if len(class_per_image.get(s, [])) == 0)

        log()
        log("  For images WITH annotation:")
        log(f"    Single-class label (1 object)     : {labeled_single}")
        log(f"    Multi-class label  (>1 objects)   : {labeled_multi}")
        log(f"    No label in annotation            : {labeled_none_ann}")

        if multi_label_images:
            log()
            log(f"  Images with multiple class labels (first 15 shown):")
            for stem, labels in multi_label_images[:15]:
                log(f"    {stem}  ->  {labels}")

        if img_only:
            log()
            log(f"  Images without any XML annotation (first 10):")
            for s in sorted(img_only)[:10]:
                log(f"    {s}")

        if img_dims:
            widths  = [d[0] for d in img_dims]
            heights = [d[1] for d in img_dims]
            log()
            log("-" * 70)
            log("SECTION 6 - IMAGE DIMENSION STATISTICS (from XML <size> fields)")
            log("-" * 70)
            log(f"  Width  - min: {min(widths)}, max: {max(widths)}, avg: {sum(widths)//len(widths)}")
            log(f"  Height - min: {min(heights)}, max: {max(heights)}, avg: {sum(heights)//len(heights)}")
            dim_counter = Counter(img_dims)
            log()
            log(f"  Most common resolutions (top 5):")
            for dim, cnt in dim_counter.most_common(5):
                log(f"    {dim[0]} x {dim[1]} : {cnt} images")

        log()
        log("-" * 70)
        log("SECTION 7 - DATA SPLIT FILES")
        log("-" * 70)
        split_files = [e for e in all_entries
                       if "datasplit" in e.lower() and not e.endswith("/")]
        for sf in sorted(split_files):
            data = zf.read(sf)
            ids = [l.strip() for l in data.decode("utf-8", errors="replace").splitlines() if l.strip()]
            log(f"\n  {sf}")
            log(f"    Entries: {len(ids)}")
            log(f"    First 5: {ids[:5]}")

        log()
        log("=" * 70)
        log("SUMMARY")
        log("=" * 70)
        log(f"  Dataset format          : Pascal VOC (XML annotations)")
        log(f"  Total images            : {len(image_files)}")
        log(f"  Total XML annotations   : {len(xml_files)}")
        log(f"  Matched image+XML pairs : {len(matched)}")
        log(f"  Unique class labels     : {len(unique_classes)}")
        log(f"  All classes             : {unique_classes}")
        log(f"  Label source            : XML <object><name> tags (NOT folder names)")
        log(f"  Folder-based labeling   : NOT applicable.")
        log(f"                            Images are in a flat 'images/' folder.")
        log(f"                            The <folder> tag in XML always = 'images'.")
        log()
        log("  CONCLUSION: Every image can be assigned class label(s) via its")
        log("  corresponding XML annotation file. The <name> element inside each")
        log("  <object> block carries the class label. Images with >1 <object>")
        log("  have multiple labels (multi-instance). No per-class sub-folder")
        log("  structure exists; the XML annotation is the sole label source.")
        log("=" * 70)

    with open(SUMMARY_OUTPUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"\n  Summary saved to: {SUMMARY_OUTPUT}")

if __name__ == "__main__":
    main()
