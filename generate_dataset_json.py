import os
import json
import argparse

def main():
    parser = argparse.ArgumentParser(description="Generate dataset JSON for DINOv3 3D training")
    parser.add_argument("--data_dir", type=str, required=True, help="Directory containing .nii.gz files")
    parser.add_argument("--output_file", type=str, default="dataset.json", help="Output JSON file path")
    args = parser.parse_args()

    data_dir = args.data_dir
    output_file = args.output_file

    if not os.path.exists(data_dir):
        print(f"Error: Directory {data_dir} does not exist.")
        return

    file_list = []
    # Walk through the directory to find all .nii.gz files
    for root, dirs, files in os.walk(data_dir):
        for file in files:
            if file.endswith(".nii.gz"):
                # Get absolute path
                abs_path = os.path.abspath(os.path.join(root, file))
                file_list.append({"image": abs_path})

    print(f"Found {len(file_list)} .nii.gz files.")

    # Write to JSON file
    with open(output_file, 'w') as f:
        json.dump(file_list, f, indent=4)

    print(f"Dataset JSON written to {output_file}")

if __name__ == "__main__":
    main()
