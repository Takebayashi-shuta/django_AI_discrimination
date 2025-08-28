import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io
import os

from django.shortcuts import render
from django.conf import settings

# --- モデルの読み込み準備 ---

# モデル構造を定義（保存時と同じ構造）
# pretrained=False で、重みは読み込まずに構造だけ用意
net_load = models.vgg19_bn(pretrained=False)
in_features = net_load.classifier[6].in_features
net_load.classifier[6] = nn.Linear(in_features, 2) # クラス数に合わせて変更
net_load.avgpool = nn.Identity()

# 学習済みモデルのパスを指定
# settings.BASE_DIR は manage.py があるディレクトリを指す
model_path = os.path.join(settings.BASE_DIR, 'classifier', 'ml_model', 'vgg19bn_transfer_dogcat.pth')

# 状態辞書を読み込み
# map_location でCPU/GPU環境の違いに対応
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
net_load.load_state_dict(torch.load(model_path, map_location=device))

# 推論モードに切り替え
net_load.eval()

# クラス名を定義 フォルダ名に合わせて変更
CLASSES = ["cat","dog"]

# 画像の前処理を定義
transform = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(0.5, 0.5)
])

def predict(request):
    context = {}
    if request.method == 'POST' and request.FILES.get('image'):
        # アップロードされた画像ファイルを取得
        image_file = request.FILES['image']

        # メモリ上で画像を読み込み
        image_bytes = image_file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        
        # 画像をテンソルに変換し、前処理を適用
        # unsqueeze(0)でバッチ次元を追加 (1, 3, 224, 224)
        img_tensor = transform(image).unsqueeze(0).to(device)

        # モデルで予測
        with torch.no_grad():
            outputs = net_load(img_tensor)
            
            # 確率に変換
            probabilities = nn.functional.softmax(outputs[0], dim=0)
            
            # 最も確率の高いクラスを取得
            confidence, predicted_idx = torch.max(probabilities, 0)
            
            predicted_class = CLASSES[predicted_idx.item()]
            confidence_percent = confidence.item() * 100

        # 結果をcontextに追加
        context['predicted_class'] = predicted_class
        context['confidence'] = f'{confidence_percent:.1f}'
        
        # 画像をBase64エンコードしてテンプレートに渡す
        import base64
        encoded_img = base64.b64encode(image_bytes).decode('utf-8')
        context['uploaded_image'] = f'data:{image_file.content_type};base64,{encoded_img}'

    return render(request, 'classifier/index.html', context)