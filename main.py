from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import Response
from PIL import Image
import io, os
import uvicorn
import numpy as np
import cv2
import insightface
from insightface.app import FaceAnalysis
import pathlib
import requests

app = FastAPI(
    title="FitIn AI Sub-Server",
    description="InsightFace 얼굴 합성 + CatVTON 가상 피팅 서버",
    version="3.0.0"
)

ASSETS_DIR = "assets"
COLAB_NGROK_URL = "https://urethane-trench-disdain.ngrok-free.dev"
## colab 새로 돌릴때 마다 링크 달라져서 바꿔줘야함

print("-> AI Face Swap 딥러닝 모델 로드 중...")
app_face = FaceAnalysis(name='buffalo_l')
app_face.prepare(ctx_id=0, det_size=(640, 640))
home_dir = pathlib.Path.home()
inswapper_path = os.path.join(home_dir, ".insightface", "models", "inswapper_128.onnx")
swapper = insightface.model_zoo.get_model(inswapper_path)
print("-> AI 딥러닝 모델 로드 완료!")


@app.post("/api/v1/try-on")
async def try_on(
    user_face: UploadFile = File(...),
    garment_file: UploadFile = File(...),
    category: str = Form(...)
):
    print("====== [AI 서버] Face Swap + CatVTON 가상 피팅 시작 ======")
    print(f"카테고리: {category}")

    mannequin_path = os.path.join(ASSETS_DIR, "mannequin_base.jpg")
    if not os.path.exists(mannequin_path):
        return Response(content="mannequin_base.jpg 없음".encode(), status_code=500)

    try:
        face_bytes = await user_face.read()
        user_pil = Image.open(io.BytesIO(face_bytes)).convert("RGB")
        user_cv = cv2.cvtColor(np.array(user_pil), cv2.COLOR_RGB2BGR)
        print(f"-> 유저 얼굴 이미지 로드 성공 (크기: {user_pil.size})")

        mannequin_cv = cv2.imread(mannequin_path)
        print(f"-> 마네킹 베이스 이미지 로드 성공")

        user_faces = app_face.get(user_cv)
        mannequin_faces = app_face.get(mannequin_cv)

        if len(user_faces) == 0 or len(mannequin_faces) == 0:
            print("⚠️ 얼굴 인식 실패 → 기본 마네킹 사용")
            output_cv = mannequin_cv
        else:
            print("-> 페이스 스왑 가동...")
            output_cv = swapper.get(mannequin_cv, mannequin_faces[0], user_faces[0], paste_back=True)
            print("-> 페이스 스왑 완료!")

        person_img = Image.fromarray(cv2.cvtColor(output_cv, cv2.COLOR_BGR2RGB))

        garment_bytes = await garment_file.read()
        person_bytes_io = io.BytesIO()
        person_img.save(person_bytes_io, format="JPEG")
        person_bytes_io.seek(0)

        print("-> Colab CatVTON 서버에 의류 합성 요청 중...")
        response = requests.post(
            f"{COLAB_NGROK_URL}/api/v1/catvton",
            files={
                "person_image": ("person.jpg", person_bytes_io, "image/jpeg"),
                "garment_file": ("garment.jpg", garment_bytes, "image/jpeg"),
            },
            data={"category": category},
            timeout=300
        )
        response.raise_for_status()

        print("====== [AI 서버] CatVTON 합성 완료 → Spring Boot로 반환 ======\n")
        return Response(content=response.content, media_type="image/png")

    except Exception as e:
        print(f"❌ 에러 발생: {str(e)}")
        return Response(content=f"Error: {str(e)}".encode(), status_code=500)


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
