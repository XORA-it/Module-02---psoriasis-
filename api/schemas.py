"""
Response schema reference for the /predict endpoint (documentation only -
not enforced at runtime unless you add pydantic/marshmallow validation).

{
    "skin_tone_group": "Light" | "Medium" | "Dark",
    "label": "Normal" | "Early Psoriasis" | "Psoriasis",
    "confidence": float,            # 0-100
    "mask_overlay_base64": str,     # PNG, base64-encoded
    "original_image_base64": str    # PNG, base64-encoded
}
"""
