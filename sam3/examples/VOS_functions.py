import torch
import numpy as np
from sam3.model_builder import build_sam3_video_model
import cv2
import os, shutil, glob, re

class sam3_vos : 
    def __init__(self):

        # select the device for computation
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
        print(f"using device: {device}")


        sam3_model = build_sam3_video_model()
        self.predictor = sam3_model.tracker
        self.predictor.backbone = sam3_model.detector.backbone
        self.predictor.offload_output_to_cpu_for_eval = False
        self.obj_list = set()


    def load_video(self, video_path = '/home/jenna/Downloads/output_video2.mp4') : 
        
        print(f'video path : {video_path}')

        self.inference_state = self.predictor.init_state(
            video_path,
            offload_video_to_cpu=True,  # 비디오 데이터를 CPU에 둠 (OOM 방지 핵심)
        )
        self.predictor.clear_all_points_in_video(self.inference_state)
        
        #load frames
        cap = cv2.VideoCapture(video_path)
        self.video_frames_for_vis = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            self.video_frames_for_vis.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()


    def load_images(self, img_path = '/home/jenna/workspace/naviLabel/navi_labeling/blue_pallet_images',) : 
        print('image dir path : ', img_path)

        # 1.  change the image name to manage, and get saved dir path


        parent, folder_name = os.path.split(img_path)
        video_path = os.path.join(parent, 'images', folder_name)
        os.makedirs(video_path, exist_ok=True)

        print('image copied dir path : ', video_path)        

        def extract_number(filename):
            numbers = re.findall(r'\d+', filename)
            return int(numbers[0]) if numbers else 0

        files = glob.glob(os.path.join(img_path, "*.jpg"))
        files.sort(key=extract_number) # 파일명 내부 숫자를 기준으로 정렬

        for i, old_path in enumerate(files):
            # 이름을 00000, 00001 형식으로 5자리 숫자로 맞춤 (자릿수가 맞아야 나중에 정렬이 안 꼬임)
            new_name = f"{i:05d}.jpg"
            new_path = os.path.join(video_path, new_name)
            
            shutil.copy(old_path, new_path)
        
        print('success to copy all the images from ', img_path, 'to ', video_path, '!')
        
        # 2. create self infernece_state with new genterated image dir path
        self.inference_state = self.predictor.init_state(
            video_path= video_path,
            offload_video_to_cpu=True,  # 비디오 데이터를 CPU에 둠 (OOM 방지 핵심)
        )

        # self.inference_state['images'] = ??


        self.predictor.clear_all_points_in_video(self.inference_state)
        
        # 3. load image frames, and save it to video_frames_fir_vis
        img_files = sorted(glob.glob(os.path.join(video_path, "*.jpg")))
        self.video_frames_for_vis = []

        for img_path in img_files:
            img = cv2.imread(img_path)
            if img is None:
                continue
            self.video_frames_for_vis.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


    def predict_one_frame_mask_with_visual_prompt(
            self, 
            points : list, labels : list, 
            ann_frame_idx = 0 , ann_obj_id = 1, 
            ) : 

        '''
        ann_frame_idx :  the frame index we interact with 
        ann_obj_id : give a unique id to each object we interact with (it can be any integers)
        points : point prompt coordinate list. [ [x1, y1], [x2, y2] .... ] 
        labels : point prompt's type array. 1 : positive, 0 : negative [label1, label2 ....]

        '''

        print(f'==================make point input on the {ann_frame_idx} th frame==================')

        points = np.array(points, dtype=np.float32)
        labels = np.array(labels, np.int32)

        frame = self.video_frames_for_vis[ann_frame_idx]

        width, height = frame.shape[1], frame.shape[0]

        rel_points = [[x / width, y / height] for x, y in points]

        points_tensor = torch.tensor(rel_points, dtype=torch.float32)
        points_labels_tensor = torch.tensor(labels, dtype=torch.int32)

        '''RETURN _, out_obj_ids, low_res_masks, video_res_masks'''

        _, out_obj_ids, low_res_masks, video_res_masks = self.predictor.add_new_points(
            inference_state=self.inference_state,
            frame_idx=ann_frame_idx,
            obj_id=ann_obj_id,
            points=points_tensor,
            labels=points_labels_tensor,
            clear_old_points=False,
        )
        self.obj_list.update(out_obj_ids)


        return  _, out_obj_ids, low_res_masks, video_res_masks

    def VOS_propagate_from_frame(
            self, 
            start_frame_idx = 0,
            max_frame_num_to_track = -1,
            reverse = False, # choose forward / backward direction 
            ) : 

        # video_segments = {} 
        device = 'cpu'
        if max_frame_num_to_track == -1 : # there is no max index boundary, just propagate it all. 
            max_frame_num_to_track = len(self.video_frames_for_vis)

        for frame_idx, obj_ids, low_res_masks, video_res_masks, obj_scores in self.predictor.propagate_in_video(
                self.inference_state, start_frame_idx, max_frame_num_to_track, reverse, propagate_preflight=True
            ):
                
                # 1. 기본 정보 설정 (H, W)
                # video_res_masks shape: [N_obj, 1, H, W]
                H, W = video_res_masks.shape[-2:]
                
                # 결과를 담을 딕셔너리 초기화
                yolo_batch = {
                    'cls': torch.tensor(obj_ids, dtype=torch.int64).to(device),
                    'bboxes': [],
                    'segments': [],
                    'ori_shape': (H, W),
                    'img_sz': (H, W),
                    'frame_idx': frame_idx
                }

                # 2. 각 객체별로 마스크 처리 (Bounding Box & Polygons)
                for i, obj_id in enumerate(obj_ids):
                    # 마스크 꺼내기 및 이진화 (H, W)
                    mask_np = (video_res_masks[i] > 0.0).cpu().numpy().astype(np.uint8).squeeze()
                    
                    # 외곽선 추출
                    contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    
                    if len(contours) > 0:
                        # 가장 큰 외곽선 선택 (또는 모든 외곽선 병합)
                        c = max(contours, key=cv2.contourArea)
                        
                        # --- Bbox 계산 (YOLO style: cx, cy, w, h normalized) ---
                        x, y, w, h = cv2.boundingRect(c)
                        cx, cy = (x + w / 2) / W, (y + h / 2) / H
                        bw, bh = w / W, h / H
                        yolo_batch['bboxes'].append([cx, cy, bw, bh])
                        
                        # --- Segments 계산 (Polygon normalized) ---
                        poly = c.reshape(-1, 2).astype(np.float32)
                        poly[:, 0] /= W  # x normalize
                        poly[:, 1] /= H  # y normalize
                        yolo_batch['segments'].append(torch.from_numpy(poly).to(device))
                    else:
                        # 마스크가 없는 경우 빈 값 처리
                        yolo_batch['bboxes'].append([0.0, 0.0, 0.0, 0.0])
                        yolo_batch['segments'].append(torch.zeros((0, 2)).to(device))

                # 리스트 형태의 bboxes를 텐서로 변환
                yolo_batch['bboxes'] = torch.tensor(yolo_batch['bboxes'], dtype=torch.float32).to(device)

                # 결과 yield
                yield frame_idx, yolo_batch
        '''
        
        for frame_idx, obj_ids, low_res_masks, video_res_masks, obj_scores in self.predictor.propagate_in_video(self.inference_state,start_frame_idx, max_frame_num_to_track, reverse,propagate_preflight=True ):    
            # video_segments[frame_idx] = {
            #     out_obj_id: (video_res_masks[i] > 0.0).cpu().numpy() for i, out_obj_id in enumerate(self.obj_ids)
            # }

            # self.video_frames_for_vis[frame_idx] -> original input image

            # out_obj_id, out_mask in video_segments[frame_idx].items()
            # video_segments[frame_idx]-> have mask per each obj. 

            # video_segments[frame_idx] -> key : obj_id , value : mask of obj_id

            # for obj_id, obj_mask in video_segments[frame_idx].items() :
            cls -> obj_ids (list -> to tensor)            
            bboxes -> get bbox of mask (obj_mask) and change yolo-style coordinate
            segments -> get polygon of mask  (obj_mask) and change to yolo-style coordinate
            "ori_shape": get video_res_masks's H, W and save it 


            #     'cls': tensor(...),          # 클래스 번호들이 담긴 텐서
            #     'bboxes': tensor(...),       # (선택사항) 바운딩 박스 좌표 텐서
            #     'segments': [                # 세그멘테이션 폴리곤 좌표 (리스트 내 텐서)
            #         tensor([[x1, y1], [x2, y2], ...]), 
            #         tensor([[x1, y1], ...]),
            #         ...
            #     ],
            #     "ori_shape": (720, 1280), # 원본 영상 크기
            #     'im_file': ['path/to/img1', 'path/to/img2', ...] # 원본 파일 경로
            # }
            yield frame_idx,obj_ids, video_segments[frame_idx]            
        '''


