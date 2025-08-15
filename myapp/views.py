from django.shortcuts import render
from ultralytics import YOLO
import cv2
from myapp.models import Uploads
from django.core.files.base import ContentFile

# Pest names
classNames = [
    'army worm', 'legume blister beetle', 'red spider', 'rice gall midge',
    'rice leaf roller', 'rice leafhopper', 'rice water weevil', 'wheat phloeothrips',
    'white backed plant hopper', 'yellow rice borer'
]

# Recommended fertilizers
fertilizers = [
    'Imidacloprid Spray', 'Imidacloprid + Acetamiprid', 'Imidacloprid + Thiamethoxam',
    'Thiamethoxam + Acetamiprid', 'Thiamethoxam + Imidacloprid',
    'Acetamiprid + Thiamethoxam', 'Acetamiprid + Imidacloprid',
    'Thiamethoxam + Imidacloprid + Acetamiprid'
]

def detect_objects_on_image(img):
    # Load YOLO model only when needed
    model = YOLO("static/insect_detect_best.pt")
    results = model.predict(img)
    result = results[0]
    output = []
    for box in result.boxes:
        x1, y1, x2, y2 = [round(x) for x in box.xyxy[0].tolist()]
        class_id = int(box.cls[0].item())
        prob = round(box.conf[0].item(), 2)
        output.append([x1, y1, x2, y2, result.names[class_id], prob, class_id])
    return output

def index(request):
    if request.method == "GET":
        return render(request, 'index.html')

    if request.method == "POST":
        try:
            img_file = request.FILES.get('myimg')
            uploads = Uploads(in_image=img_file)
            uploads.save()

            img_path = "media/" + str(uploads.in_image)
            img = cv2.imread(img_path)

            detections = detect_objects_on_image(img)
            pest_name = ""
            fertilizer = ""

            for x1, y1, x2, y2, name, conf, cls in detections:
                pest_name = classNames[cls]
                fertilizer = fertilizers[cls]
                cv2.rectangle(img, (x1, y1), (x2, y2), (255, 0, 255), 2)
                cv2.putText(img, f'{name.upper()} {int(conf*100)}%',
                            (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 0, 255), 2)

            ret, buf = cv2.imencode('.jpg', img)
            content = ContentFile(buf.tobytes())
            uploads.out_image.save('output.jpg', content)

            data = {
                'pest_name': pest_name,
                'fertilizer': fertilizer,
                'img_out': 'media/' + str(uploads.out_image)
            }

        except Exception as e:
            print("Error:", e)
            data = {}

        return render(request, 'index.html', data)
