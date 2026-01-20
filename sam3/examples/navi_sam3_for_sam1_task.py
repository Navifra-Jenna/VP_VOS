
import os
import numpy as np
from PIL import Image
import cv2

# if using Apple MPS, fall back to CPU for unsupported ops
import torch
import matplotlib.pyplot as plt
import sam3
from sam3 import build_sam3_image_model
import time 
from sam3.model.sam3_image_processor import Sam3Processor

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
dir_list = ["animals", 'farm', 'foods', 'general', 'indoor','Logistic_general_image', 'medical', 'mukbang', 'nature', 'navi', 'road_image', 'school', 'skyview', 'synthesize']
root_dir_path = "/home/jenna/workspace/test_images/images/"
sam3_root = os.path.join(os.path.dirname(sam3.__file__), "..")

start = time.time()

# select the device for computation
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print(f"using device: {device}")
#774->718

end = time.time()
print(f' 1: cost time {end-start}')
start = end 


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


np.random.seed(3)

end = time.time()
print(f' 2: cost time {end-start}')
start = end 

def save_masks(image, masks, idx, scores, save_dir, filename_prefix, point_coords=None, input_labels=None, borders=True):
    """
    동일한 이름의 파일이 있으면 숫자를 올리며(mask_1, mask_2...) 중복 없이 저장합니다.
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)

    for i, (mask, score) in enumerate(zip(masks, scores)):
        # --- [핵심] 중복되지 않는 파일 번호 찾기 로직 ---
        counter = 1
        while True:
            # 예: 00000_idx0_mask_1.png
            file_name = f"{filename_prefix}_{idx}.png"
            save_path = os.path.join(save_dir, file_name)
            
            # 해당 경로에 파일이 없으면 이 이름으로 확정
            if not os.path.exists(save_path):
                break
            
            # 파일이 이미 있으면 카운터 증가
            counter += 1
        # --------------------------------------------

        # 가로 세로 비율 유지하며 Figure 생성
        plt.figure(figsize=(10, 10))
        plt.imshow(image)
        
        # 기존 시각화 함수 호출
        show_mask(mask, plt.gca(), borders=borders)
        
        if point_coords is not None:
            show_points(point_coords, input_labels, plt.gca())
            
        plt.axis('off')
        
        # 확정된 save_path로 저장
        plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
        
        # 메모리 해제
        plt.close()

    
        print(f"Saved: {save_path} (Score: {score:.3f})")

def show_mask(mask, ax, random_color=False, borders = True):
    if random_color:
        color = np.concatenate([np.random.random(3), np.array([0.6])], axis=0)
    else:
        color = np.array([30/255, 144/255, 255/255, 0.6])
    h, w = mask.shape[-2:]
    mask = mask.astype(np.uint8)
    mask_image =  mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    if borders:
        contours, _ = cv2.findContours(mask,cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE) 
        # Try to smooth contours
        contours = [cv2.approxPolyDP(contour, epsilon=0.01, closed=True) for contour in contours]
        mask_image = cv2.drawContours(mask_image, contours, -1, (1, 1, 1, 0.5), thickness=2) 
    ax.imshow(mask_image)

def show_points(coords, labels, ax, marker_size=375):
    pos_points = coords[labels==1]
    neg_points = coords[labels==0]
    ax.scatter(pos_points[:, 0], pos_points[:, 1], color='green', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], color='red', marker='*', s=marker_size, edgecolor='white', linewidth=1.25)   

def show_box(box, ax):
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, edgecolor='green', facecolor=(0, 0, 0, 0), lw=2))    

def show_masks(image, masks, scores, point_coords=None, box_coords=None, input_labels=None, borders=True):
    for i, (mask, score) in enumerate(zip(masks, scores)):
        plt.figure(figsize=(10, 10))
        plt.imshow(image)
        show_mask(mask, plt.gca(), borders=borders)
        if point_coords is not None:
            assert input_labels is not None
            show_points(point_coords, input_labels, plt.gca())
        if box_coords is not None:
            # boxes
            show_box(box_coords, plt.gca())
        if len(scores) > 1:
            plt.title(f"Mask {i+1}, Score: {score:.3f}", fontsize=18)
        plt.axis('off')
        plt.show()


# image = Image.open("/home/jenna/workspace/VP_VOS/sam3/assets/images/00000.jpg")
# image = Image.open("/home/jenna/workspace/VP_VOS/sam3/assets/images/groceries.jpg")


end = time.time()
print(f' 3: cost time {end-start}')
start = end 

bpe_path = '/home/jenna/workspace/VP_VOS/sam3/sam3/assets/bpe_simple_vocab_16e6.txt.gz'
model = build_sam3_image_model(bpe_path=bpe_path, enable_inst_interactivity=True)
#4444 ~ 4451  4486
end = time.time()
print(f' 4: cost time {end-start}')
start = end 

processor = Sam3Processor(model)
# inference_state = processor.set_image(image)
#4433 4477 4481
end = time.time()
print(f' 5: cost time {end-start}')
start = end 


idx = 'sam3'
for dir in dir_list : 
# 1. 경로 설정

    end = time.time()
    print(f' 7: cost time {end-start}')
    start = end 

    input_dir = os.path.join(root_dir_path, dir)
    grid_result_name= f'{dir}_grid_results_test'
    
    base_output_folder = os.path.join(root_dir_path, grid_result_name)
    # save_it = True
    end = time.time()
    print(f' 8: cost time {end-start}')
    start = end 

    # 2. 폴더 내 파일 목록 가져오기 (이미지 확장자 필터링)
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.webp')
    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(valid_extensions)]

    print(f"총 {len(image_files)}개의 이미지를 처리합니다.")
    
    end = time.time()
    print(f' 9: cost time {end-start}')
    start = end 

    # 3. 이미지별 루프 시작
    for img_idx, image_name in enumerate(image_files):
        print(f"\n>>> [{img_idx + 1}/{len(image_files)}] Processing: {image_name}")
        
        end = time.time()
        print(f' 10: cost time {end-start}')
        start = end 

        # 이미지 로드
        image_path = os.path.join(input_dir, image_name)
        image = Image.open(image_path).convert("RGB") # 형식 통일을 위해 convert 권장
        width, height = image.size
        

        end = time.time()
        print(f' 11: cost time {end-start}')
        start = end 

        # 해당 이미지의 추론 상태 설정 4482-> 5851
        inference_state = processor.set_image(image)
        
        # 4. 10x10 그리드 좌표 생성 (이미지마다 크기가 다를 수 있으므로 매번 계산)
        grid_num = 10
        cols = np.linspace(0, width, grid_num + 1)
        rows = np.linspace(0, height, grid_num + 1)
        
        grid_points = []
        for i in range(grid_num):
            for j in range(grid_num):
                center_x = (cols[j] + cols[j+1]) / 2
                center_y = (rows[i] + rows[i+1]) / 2
                grid_points.append((center_x, center_y))

        end = time.time()
        print(f' 12: cost time {end-start}')
        start = end 
        # 5. 그리드 포인트별 루프 시작
        for pt_idx, (px, py) in enumerate(grid_points):
            input_point = np.array([[px, py]])
            input_label = np.array([1])



            end = time.time()
            print(f' 13: cost time {end-start}')
            start = end 


            # 추론 수행(5861 -> 6119, 6095 -> 6097)
            masks, scores, logits = model.predict_inst(
                inference_state,
                point_coords=input_point,
                point_labels=input_label,
                multimask_output=False,
            )

            end = time.time()
            print(f' 14: cost time {end-start}')
            start = end 

            # 결과 정렬 6119->6082
            sorted_ind = np.argsort(scores)[::-1]
            masks = masks[sorted_ind]
            scores = scores[sorted_ind]
            
            

            end = time.time()
            print(f' 15: cost time {end-start}')
            start = end 
            # 6. 저장 로직
            image_output_dir = os.path.join(base_output_folder, image_name[:-4])
            if not os.path.exists(image_output_dir):
                os.makedirs(image_output_dir)
            
            save_masks(
                image=image,
                masks=masks,
                scores=scores,
                idx= idx,
                save_dir=image_output_dir,
                filename_prefix=f"{image_name[:-4]}_pt{pt_idx:03d}",
                point_coords=input_point,
                input_labels=input_label,
                borders=True
            )

            end = time.time()
            print(f' 16: cost time {end-start}')
            start = end 

        print(f"--- 완료: {image_name} (100개 포인트 저장 완료)")

    print(f"\n✨ {dir} directory 이미지 처리가 완료되었습니다!")




# masks, scores, logits = model.predict_inst(
#     inference_state,
#     point_coords=input_point,
#     point_labels=input_label,
#     multimask_output=False,
# )

# sorted_ind = np.argsort(scores)[::-1]
# masks = masks[sorted_ind]
# scores = scores[sorted_ind]
# logits = logits[sorted_ind]

# show_masks(image, masks, scores, point_coords=input_point, input_labels=input_label, borders=True)