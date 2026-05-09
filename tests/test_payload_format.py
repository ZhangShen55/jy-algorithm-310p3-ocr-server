from app.schemas.ocr import OCRRequest


def test_request_schema():
    req = OCRRequest(key=["image"], value=["abc"])
    assert req.key[0] == "image"
