
import torch
import glob
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np

import sam3
import torch
from PIL import Image
from sam3.visualization_utils import show_box, show_mask, show_points


# select the device for computation
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"using device: {device}")

if device.type == "cuda":
    # use bfloat16 for the entire notebook
    torch.autocast("cuda", dtype=torch.bfloat16).__enter__()
    # turn on tfloat32 for Ampere GPUs (https://pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-devices)
    if torch.cuda.get_device_properties(0).major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

elif device.type == "mps":
    print(
        "\nSupport for MPS devices is preliminary. SAM 3 is trained with CUDA and might "
        "give numerically different outputs and sometimes degraded performance on MPS. "
        "See e.g. https://github.com/pytorch/pytorch/issues/84936 for a discussion."
    )


# font size for axes titles
plt.rcParams["axes.titlesize"] = 12
plt.rcParams["figure.titlesize"] = 12

sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")

print('==================start building sam3 video model=======================')


from sam3.model_builder import build_sam3_video_model

sam3_model = build_sam3_video_model()
predictor = sam3_model.tracker
predictor.backbone = sam3_model.detector.backbone

predictor.offload_output_to_cpu_for_eval = False

import os
import shutil
import glob
import re

print("=========================load video file================================")

version = 'image'

if version == 'image' : 
    source_dir = '/home/jenna/workspace/naviLabel/navi_labeling/blue_pallet_images' 
    video_path = '/home/jenna/workspace/naviLabel/navi_labeling/blue_pallet_images_renamed'

    # 2. 새 디렉토리 생성 (없으면 만듦)
    if not os.path.exists(video_path):
        os.makedirs(video_path)
        print(f"새 디렉토리를 생성했습니다: {video_path}")

    # 3. 파일 목록 가져오기 및 정렬
    # 파일명 안에 숫자가 포함된 경우(img_1, img_10 등)를 위해 숫자 기준 정렬을 수행합니다.
    def extract_number(filename):
        numbers = re.findall(r'\d+', filename)
        return int(numbers[0]) if numbers else 0

    files = glob.glob(os.path.join(source_dir, "*.jpg"))
    files.sort(key=extract_number) # 파일명 내부 숫자를 기준으로 정렬

    # 4. 복사 및 이름 변경 실행
    print("파일 복사 및 이름 변경 시작...")
    for i, old_path in enumerate(files):
        # 이름을 00000, 00001 형식으로 5자리 숫자로 맞춤 (자릿수가 맞아야 나중에 정렬이 안 꼬임)
        new_name = f"{i:05d}.jpg"
        new_path = os.path.join(video_path, new_name)
        
        # 파일 복사 (shutil.copy 사용 시 원본 유지)
        shutil.copy(old_path, new_path)

    print(f"성공: 총 {len(files)}개의 이미지가 {video_path}로 복사되었습니다.")
    
else : 
    video_path = '/home/jenna/Downloads/output_video2.mp4'
print(f'video path : {video_path}')

# inference_state = predictor.init_state(
#     video_path=video_path, 
#     offload_video_to_cpu=True,  # 비디오 데이터를 CPU에 둠 (OOM 방지 핵심)
#     offload_state_to_cpu=True   # 추론 상태 데이터도 CPU에 둠 (추가 메모리 확보)
# )


inference_state = predictor.init_state(
    video_path=video_path, 
    offload_video_to_cpu=True,  # 비디오 데이터를 CPU에 둠 (OOM 방지 핵심)
)

print('===================clear all points record ...==========================')
predictor.clear_all_points_in_video(inference_state)


import glob
import os
import cv2


video_frames_for_vis = []

if version == 'image' : 
    # 1. 이미지 파일들이 들어있는 폴더 경로

    img_files = sorted(glob.glob(os.path.join(video_path, "*.jpg")))


    # 3. 이미지 하나씩 읽어서 리스트에 추가
    for img_path in img_files:
        img = cv2.imread(img_path)
        if img is None:
            continue
        # OpenCV는 BGR로 읽으므로 RGB로 변환 (기존 비디오 코드와 동일)
        video_frames_for_vis.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    # 결과 확인
    frame0 = video_frames_for_vis[0]
    width, height = frame0.shape[1], frame0.shape[0]

    print(f"총 {len(video_frames_for_vis)}개의 프레임을 로드했습니다.")

else : 
    # load the frames for visualization
    cap = cv2.VideoCapture(video_path)
    first = True
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if first : 
            print('type of frame : q', type(frame))
            print('shape of frame : ', frame.shape)
            first= False
        video_frames_for_vis.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()

    frame0 = video_frames_for_vis[0]
    width, height = frame0.shape[1], frame0.shape[0]




ann_frame_idx = 0  # the frame index we interact with
ann_obj_id = 1  # give a unique id to each object we interact with (it can be any integers)
print(f'==================make point input on the {ann_frame_idx} th frame==================')

# Let's add a positive click at (x, y) = (210, 350) to get started
points = np.array([[1000,200]], dtype=np.float32)
# for labels, `1` means positive click and `0` means negative click
labels = np.array([1], np.int32)

rel_points = [[x / width, y / height] for x, y in points]

points_tensor = torch.tensor(rel_points, dtype=torch.float32)
points_labels_tensor = torch.tensor(labels, dtype=torch.int32)

_, out_obj_ids, low_res_masks, video_res_masks = predictor.add_new_points(
    inference_state=inference_state,
    frame_idx=ann_frame_idx,
    obj_id=ann_obj_id,
    points=points_tensor,
    labels=points_labels_tensor,
    clear_old_points=False,
)
print(f'out_obj_ids : {out_obj_ids}')
# 1. 상태를 저장할 변수 초기화
is_paused = False
is_running = True  # 프로그램 실행 상태
# 2. 시각화 보조 함수 (상태 메시지 포함)
def update_display(frame_idx, status):
    plt.figure(1)
    plt.clf()
    
    # 상태에 따른 색상 설정
    if status == "pause":
        color = 'red'
        status_text = "● pause ( restart: 'p')"
    else:
        color = 'green'
        status_text = "▶ running ... (pause: 'p')"

    # 제목 설정
    plt.title(f"Frame: {frame_idx} out of {len(video_frames_for_vis)}| {status_text}", color=color, fontsize=14, fontweight='bold')
    
    # 배경 영상 및 마스크 출력
    plt.imshow(video_frames_for_vis[frame_idx])
    if frame_idx in video_segments:
        for out_obj_id, out_mask in video_segments[frame_idx].items():
            show_mask(out_mask, plt.gca(), obj_id=out_obj_id)
    
    
    # 화면 구석에 강조 텍스트 박스 추가
    plt.text(10, 40, status_text, color='white', fontsize=12, fontweight='bold',
             bbox=dict(facecolor=color, alpha=0.7, edgecolor='none'))
    
    plt.draw()
    # fig.canvas.draw_idle()   # 창이 한가할 때 다시 그리도록 예약
    # fig.canvas.flush_events() # 밀려 있는 키보드/마우스 이벤트를 즉시 처리
    plt.pause(0.0000001)



# 3. 키보드 이벤트 핸들러
def on_key(event):
    global is_paused, is_running
    if event.key == 'p':
        is_paused = not is_paused
        print(f"\n[alert] {'pause' if is_paused else 'restart'}")
    elif event.key == 'q':
        print("\n[alert] 'q' button pressed - exit the program. ")
        is_running = False
        is_paused = False # pause 루프 탈출용

# 4. 창 닫기('X' 버튼) 이벤트 핸들러
def on_close(event):
    global is_running, is_paused
    print("\n[alert] window closed - finish the program")
    is_running = False
    is_paused = False

# 1. 인터랙티브 모드 활성화 (맨 처음 한 번만)


plt.ion() 
# 2. 고정된 창 생성 (번호를 1번으로 지정)
fig = plt.figure(1, figsize=(9,6))

# 이벤트 연결 (키 누름 및 창 닫기)
fig.canvas.mpl_connect('key_press_event', on_key)
fig.canvas.mpl_connect('close_event', on_close)
print(">>> press 'p' button to pause/restart.. ")


# show the results on the current (interacted) frame
print('==================show point on the frame==================')

# plt.figure(figsize=(9, 6))
plt.figure(1)
plt.clf()

plt.title(f"visual prompt with frame {ann_frame_idx}")
plt.imshow(frame0)


show_points(points, labels, plt.gca())
show_mask((video_res_masks[0] > 0.0).cpu().numpy(), plt.gca(), obj_id=out_obj_ids[0])



# [핵심] 화면에 나타날 때까지 기다리는 부분
plt.draw()        # 그리기 명령을 버퍼에 쌓음
plt.pause(1)      # <<< 이 숫자를 조정하세요 (단위: 초). 
                  # 3초 동안 창을 띄운 상태로 유지하며 화면을 렌더링하고, 
                  # 3초가 지나면 창을 닫지 않고도 자동으로 다음 줄로 넘어갑니다.predictor.offload_output_to_cpu_for_eval = True


video_segments = {}  # video_segments contains the per-frame segmentation results
import sys


once = True
try : 
    for frame_idx, obj_ids, low_res_masks, video_res_masks, obj_scores in predictor.propagate_in_video(inference_state, start_frame_idx=0, max_frame_num_to_track=len(video_frames_for_vis), reverse=False, propagate_preflight=True):
    # [핵심] 일시 정지 루프
    # [종료 체크] q를 눌렀거나 창을 닫았을 때
        if not is_running:
            break

        # fig.canvas.flush_events() 
        # plt.pause(0.001)
        # [일시 정지 루프]
        if is_paused:
            update_display(frame_idx, "pause")
            while is_paused and is_running:
                plt.pause(0.1)
            if not is_running: break

        video_segments[frame_idx] = {
            out_obj_id: (video_res_masks[i] > 0.0).cpu().numpy()
            for i, out_obj_id in enumerate(out_obj_ids)
        }

        if once  : 
            print('object ids : ', obj_ids)
            print('object_ids type : ', type(obj_ids) )

            print('video segmentation result ....')
            print('===============frame index : ', frame_idx, '==================')
            # print('video segment of frame index :', video_segments[frame_idx])
            for obj_id, obj_mask in video_segments[frame_idx].items() :
                print('obj_id : ', obj_id)
                print('obj_mask type: ', type(obj_mask))
                print('obj_mask shape : ', obj_mask.shape)
                print('obj mask data type : ', obj_mask.dtype)
                print('obj mask true index :', np.where(obj_mask))
                # with np.printoptions(threshold=np.inf):
                #     print(obj_mask[obj_mask==True])

            once = False
        update_display(frame_idx, "running")
    
    print("프로그램이 정상적으로 종료되었습니다.")        
except Exception as e:
    print(f"연산 중 오류 발생: {e}")

plt.ioff()
plt.close('all')
sys.exit(0) # 프로세스 완전 종료