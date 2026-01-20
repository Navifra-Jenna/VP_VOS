
import torch
import glob
import os
import sys

import cv2
import matplotlib.pyplot as plt
import numpy as np

import sam3
import torch
from PIL import Image
from sam3.visualization_utils import show_box, show_mask, show_points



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



def update_display(frame_idx, status):
    
    # 상태에 따른 색상 설정
    if status == "pause":
        color = 'red'
        status_text = "● pause ( restart: 'p')"
    else:
        color = 'green'
        status_text = "▶ running ... (pause: 'p')"

    # 제목 설정
    print(f"Frame: {frame_idx} out of {len(video_frames_for_vis)}| {status_text}", color=color, fontsize=14, fontweight='bold')
    
    '''
    convey~!
    video_frames_for_vis[frame_idx]!!!!!!!!!!!!
    '''
    if frame_idx in video_segments:
        for out_obj_id, out_mask in video_segments[frame_idx].items():
            show_mask(out_mask, plt.gca(), obj_id=out_obj_id)
    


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

sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")

print('==================start building sam3 video model=======================')


from sam3.model_builder import build_sam3_video_model

sam3_model = build_sam3_video_model()
predictor = sam3_model.tracker
predictor.backbone = sam3_model.detector.backbone
predictor.offload_output_to_cpu_for_eval = False

print("=========================load video file================================")

video_path = '/home/jenna/Downloads/output_video2.mp4'
print(f'video path : {video_path}')


inference_state = predictor.init_state(
    video_path=video_path, 
    offload_video_to_cpu=True,  # 비디오 데이터를 CPU에 둠 (OOM 방지 핵심)
)

print('===================clear all points record ...==========================')
predictor.clear_all_points_in_video(inference_state)

# load the frames for visualization
cap = cv2.VideoCapture(video_path)
video_frames_for_vis = []
while True:
    ret, frame = cap.read()
    if not ret:
        break
    video_frames_for_vis.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
cap.release()


frame0 = video_frames_for_vis[0]
width, height = frame0.shape[1], frame0.shape[0]


''' get this as an input!!!!!!!!'''
ann_frame_idx = 0  # the frame index we interact with 
ann_obj_id = 1  # give a unique id to each object we interact with (it can be any integers)
print(f'==================make point input on the {ann_frame_idx} th frame==================')

# Let's add a positive click at (x, y) = (210, 350) to get started
points = np.array([[520,475]], dtype=np.float32)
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

# 1. 상태를 저장할 변수 초기화
is_paused = False
is_running = True  # 프로그램 실행 상태


print(f"the frame number is {ann_frame_idx}")


video_segments = {}  # video_segments contains the per-frame segmentation results
status = 'running'

import time


for frame_idx, obj_ids, low_res_masks, video_res_masks, obj_scores \
    in predictor.propagate_in_video(
        inference_state, start_frame_idx=0, \
        max_frame_num_to_track=len(video_frames_for_vis), 
        reverse=False, propagate_preflight=True):    

    
        
    video_segments[frame_idx] = {
        out_obj_id: (video_res_masks[i] > 0.0).cpu().numpy()
        for i, out_obj_id in enumerate(out_obj_ids)
    }

    if is_paused:
        status = 'pause'
        status_text = "● pause ( restart: 'p')"
        print(f"Frame: {frame_idx} out of {len(video_frames_for_vis)}| {status_text}")
        
        while is_paused and is_running:
            time.sleep(0.1)

    if not is_running:
        break
        
    '''
    convey~!
    video_frames_for_vis[frame_idx]!!!!!!!!!!!!
    and out obj_id!!!!!!!
    '''
    yield ~~~
    