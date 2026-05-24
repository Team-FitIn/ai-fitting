from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import Response
from PIL import Image, ImageChops
import io
import os
import uvicorn
import numpy as np
import cv2
import insightface
from insightface.app import FaceAnalysis
import pathlib

app = FastAPI(
    title="FitIn AI Sub-Server (Deep Learning Face Swap)", 
    description="유저 체형별 마네킹을 매칭하고 얼굴을 합성하는 AI 서브 서버",
    version="1.4.0"
)

# 기본 에셋 폴더 경로 설정
ASSETS_DIR = "assets"

# 1. AI 얼굴 분석기 및 에이전트 초기화
print("-> AI Face Swap 딥러닝 모델 로드 중...")
app_face = FaceAnalysis(name='buffalo_l')
app_face.prepare(ctx_id=0, det_size=(640, 640))

# 2. [버그 우회] 라이브러리 경로 탐색 오류를 막기 위해 로컬 저장소 절대 경로 계산
home_dir = pathlib.Path.home()
inswapper_path = os.path.join(home_dir, ".insightface", "models", "inswapper_128.onnx")

# 다운로드된 핵심 페이스 스왑 모델을 파일 주소로 직접 로드
swapper = insightface.model_zoo.get_model(inswapper_path)
print("-> AI 딥러닝 모델 로드 완료!")


@app.post("/api/v1/try-on")
async def try_on(
    user_face: UploadFile = File(...),          # 스프링 부트에서 넘어온 유저 얼굴 파일
    garment_file: UploadFile = File(...),        # 스프링 부트가 무신사에서 안전하게 긁어온 진짜 의류 이미지 파일
    category: str = Form(...)                   # 의류 카테고리 (TOP, BOTTOM 등)
):
    print("====== [AI 서버] 딥러닝 InsightFace 기반 정교한 Face Swap 시작 ======")
    print(f"카테고리 정보: {category}")
    
    mannequin_filename = "mannequin_base.jpg" 
    mannequin_path = os.path.join(ASSETS_DIR, mannequin_filename)
    
    # 마네킹 파일 존재 여부 검증
    if not os.path.exists(mannequin_path):
        print(f"❌ 에러: {mannequin_path} 경로에 마네킹 이미지가 없습니다!")
        return Response(
            content=f"Error: {mannequin_filename} 이 assets 폴더에 존재하지 않습니다. 먼저 이미지를 넣어주세요.", 
            status_code=500
        )
    
    try:
        # 1. 스프링 부트가 보낸 유저 얼굴 이미지 로드 및 OpenCV 포맷(BGR) 변환
        face_bytes = await user_face.read()
        user_pil = Image.open(io.BytesIO(face_bytes)).convert("RGB")
        user_cv = cv2.cvtColor(np.array(user_pil), cv2.COLOR_RGB2BGR)
        print(f"-> 유저 얼굴 이미지 로드 성공 (크기: {user_pil.size})")
        
        # 2. 로컬에 저장된 마네킹 베이스 이미지 OpenCV 포맷으로 로드
        mannequin_cv = cv2.imread(mannequin_path)
        print(f"-> {mannequin_filename} 베이스 이미지 로드 성공")
        
        # 3. AI 모델을 이용해 두 사진에서 각각 얼굴 특징점 분석 및 랜드마크 추출
        user_faces = app_face.get(user_cv)
        mannequin_faces = app_face.get(mannequin_cv)
        
        if len(user_faces) == 0 or len(mannequin_faces) == 0:
            print("⚠️ 사진에서 얼굴 인식 실패! 기본 마네킹 이미지를 그대로 반환합니다.")
            output_cv = mannequin_cv
        else:
            print("-> 양쪽 사진에서 얼굴 임베딩 분석 성공! 픽셀 합성 가동...")
            # 4. 딥러닝 융합 알고리즘 가동 (얼굴 스왑)
            output_cv = swapper.get(mannequin_cv, mannequin_faces[0], user_faces[0], paste_back=True)
            print("-> AI 딥러닝 기반 픽셀 융합 및 보정 완료!")
            
        # 5. 최종 결과물 처리를 위해 OpenCV(BGR) 포맷을 다시 RGB 변환 및 PIL 객체화
        output_rgb = cv2.cvtColor(output_cv, cv2.COLOR_BGR2RGB)
        output_image = Image.fromarray(output_rgb).convert("RGBA") # 투명도 제어를 위해 RGBA 변환
        
        # -------------------------------------------------------------
        # [4단계: 의류 합성 및 흰색 배경 투명화 알고리즘 도입]
        # -------------------------------------------------------------
        print("-> 스프링 부트가 크롤링하여 전송한 실제 무신사 의류 파일 처리 진입")
        
        garment_bytes = await garment_file.read()
        garment_raw = Image.open(io.BytesIO(garment_bytes)).convert("RGB")
        print(f"-> [성공] 전송된 무신사 의류 파일 로드 완료 (크기: {garment_raw.size})")
        
        # [핵심 리팩토링] 크롤링해온 이미지의 흰색 배경을 자동으로 감지해 투명화(Alpha Mask) 처리합니다.
        # 픽셀 값이 240 이상인 밝은 배경을 마스크 영역으로 지정하여 투명 채널로 변경합니다.
        garment_rgba = garment_raw.convert("RGBA")
        data = np.array(garment_rgba)
        
        # RGB 값을 기준으로 흰색에 가까운 배경 픽셀 추출
        r, g, b, a = data[:,:,0], data[:,:,1], data[:,:,2], data[:,:,3]
        white_mask = (r > 240) & (g > 240) & (b > 240)
        data[white_mask, 3] = 0 # 흰색 배경의 알파(투명도) 값을 0으로 밀어버림
        
        # 배경이 투명해진 진짜 옷 레이어 생성
        clean_garment = Image.fromarray(data)
        
        # 마네킹 상체 스케일에 맞게 의류 레이어 비율 조절 (Warping 시뮬레이션)
        garment_w = int(output_image.width * 0.52) # 레이어가 정장 안쪽 셔츠 라인에 맞게 미세 조절
        garment_h = int(output_image.height * 0.45)
        resized_garment = clean_garment.resize((garment_w, garment_h), Image.Resampling.LANCZOS)
        
        # TOP 카테고리 기준 몸통 중심 좌표(X)와 목 아래 상체 시작선(Y) 계산
        position_x = (output_image.width // 2) - (garment_w // 2)
        position_y = int(output_image.height * 0.24) # 넥라인 위치 보정
        
        # [핵심] 그냥 paste가 아니라 resized_garment 자체를 알파 마스크로 주입하여 
        # 투명 배경은 제외하고 진짜 티셔츠 알맹이만 마네킹에 얹히도록 정밀 합성합니다.
        output_image.paste(resized_garment, (position_x, position_y), mask=resized_garment)
        print("-> [성공] 정밀 알파 마스킹 기반 가상 의류 피팅 레이어 합성 완료!")
        
        # -------------------------------------------------------------
        # 최종 결과 변환 및 전송 (다시 RGB로 복원 후 바이너리화)
        # -------------------------------------------------------------
        final_image = output_image.convert("RGB")
        img_byte_arr = io.BytesIO()
        final_image.save(img_byte_arr, format='PNG')
        img_byte_arr = img_byte_arr.getvalue()
        
        print("====== [AI 서버] 딥러닝 합성 완료 및 마네킹 이미지 반환 ====== \n")
        return Response(content=img_byte_arr, media_type="image/png")

    except Exception as e:
        print(f"❌ 가상 마네킹 딥러닝 합성 중 에러 발생: {str(e)}")
        return Response(content=f"AI Deep Learning Error: {str(e)}".encode(), status_code=500)

if __name__ == "__main__":
    # 8000번 포트에서 대기
    uvicorn.run(app, host="0.0.0.0", port=8000)