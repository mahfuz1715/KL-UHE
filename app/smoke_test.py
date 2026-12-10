import sys

import inference
from config import MODE_LABELS
from preprocessing import preprocess_bytes


def main():
    if len(sys.argv) != 2:
        print("Usage: python smoke_test.py path/to/radiograph.png")
        return 1
    modes = inference.available_modes()
    if not modes:
        print("No complete checkpoint set found in the artifacts folder.")
        return 1
    with open(sys.argv[1], "rb") as handle:
        pre = preprocess_bytes(handle.read())
    tensor = inference.image_to_tensor(pre.model_image)
    print(f"ROI method: {pre.roi_method}")
    for mode in modes:
        result = inference.predict(inference.load_bundle(mode), tensor)
        print(f"\n{MODE_LABELS[mode]}")
        print(f"  predicted grade : {result['grade']}  (gate: {result['gate_label']})")
        print(f"  gate probs      : {[round(float(p), 4) for p in result['gate_probs']]}")
        print(f"  five-class score: {[round(float(p), 4) for p in result['five_probs']]}")
        print(f"  gate entropy    : raw {result['entropy_raw']:.4f}")
        if result["referral_available"]:
            print(f"                    calibrated {result['entropy_cal']:.4f}  flagged for review: {result['referred']}")
    print("\nThis is a software check only. It is not a performance evaluation.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
