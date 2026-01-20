import matplotlib.pyplot as plt
import matplotlib.patches as patches
from VOS_functions import sam3_vos
# 1. 클래스 인스턴스 생성
vos_engine = sam3_vos()

# 2. 이미지 또는 비디오 로드 (경로는 본인의 환경에 맞게 수정)
# 이미지 모드로 테스트 시:
img_folder = '/home/jenna/workspace/naviLabel/navi_labeling/blue_pallet_images'
vos_engine.load_images(img_folder)

# 3. 첫 번째 프레임(0번)에 포인트 프롬프트 입력
# 예: x=520, y=475 지점에 positive(1) 클릭
target_frame = 0
target_obj_id = 1
points = [[1000, 200]]
labels = [1]

print("\n[Step 1] Initializing first frame mask...")
_, out_obj_ids, _, video_res_masks = vos_engine.predict_one_frame_mask_with_visual_prompt(
    points=points, 
    labels=labels, 
    ann_frame_idx=target_frame, 
    ann_obj_id=target_obj_id
)


# 시각화 설정 (확실하게 5개만 보도록 제한)
num_test_frames = 5
fig, axes = plt.subplots(1, num_test_frames, figsize=(25, 5))

print(f"\n[Step 3] Visualizing first {num_test_frames} frames...")

# 제너레이터 실행
gen = vos_engine.VOS_propagate_from_frame(start_frame_idx=0, max_frame_num_to_track=num_test_frames)

# i 대신 'idx'를 사용하여 안쪽 루프의 i와 충돌 방지
for idx, (f_idx, yolo_data) in enumerate(gen):
    # subplots 개수보다 많이 돌아가는 것 방지
    if idx >= num_test_frames:
        break
        
    ax = axes[idx]
    
    # 1. 원본 이미지 가져오기
    img = vos_engine.video_frames_for_vis[f_idx]
    H, W = yolo_data['ori_shape']
    ax.imshow(img)
    
    # 2. Polygon(Segments) 그리기
    for obj_idx, seg in enumerate(yolo_data['segments']): # 변수명을 obj_idx로 변경
        if len(seg) > 0:
            poly_pixels = seg.cpu().numpy().copy() # 안전을 위해 copy 사용
            poly_pixels[:, 0] *= W
            poly_pixels[:, 1] *= H
            
            polygon_patch = patches.Polygon(poly_pixels, closed=True, 
                                            linewidth=2, edgecolor='r', facecolor='red', alpha=0.3)
            ax.add_patch(polygon_patch)

    # 3. Bbox 그리기 및 로그 출력
    for bbox in yolo_data['bboxes']:
        cx, cy, bw, bh = bbox.cpu().numpy()
        lx = (cx - bw/2) * W
        ty = (cy - bh/2) * H
        rect_w = bw * W
        rect_h = bh * H
        
        rect = patches.Rectangle((lx, ty), rect_w, rect_h, 
                                 linewidth=1, edgecolor='blue', facecolor='none', linestyle='--')
        ax.add_patch(rect)
        
    # 터미널 로그 출력 (시각화 루프 내부)
    print(f"--- Frame {f_idx} visualized ---")
    ax.set_title(f"Frame {f_idx}")
    ax.axis('off')

plt.tight_layout()
plt.show()