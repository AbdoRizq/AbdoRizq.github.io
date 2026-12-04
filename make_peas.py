import trimesh
import numpy as np
from PIL import Image

# مقاسات كيس البسلة 400 جرام بسمك أنعم
width, height, depth = 0.155, 0.175, 0.036

# تنعيم عالي (4 مرات) لإلغاء التضليع
mesh = trimesh.creation.box(extents=[width, height, depth])
for _ in range(4):
    mesh = mesh.subdivide()

vertices = mesh.vertices.copy()
x, y, z = vertices[:, 0], vertices[:, 1], vertices[:, 2]

# قفل الحواف الجانبية والعلوية والسفلية بشكل كيس مرن ناعم
y_norm = np.abs(y) / (height / 2)
x_norm = np.abs(x) / (width / 2)
bulge = np.cos(y_norm * np.pi / 2) ** 0.7 * np.cos(x_norm * np.pi / 2) ** 0.6
vertices[:, 2] = z * (0.04 + 1.45 * np.maximum(bulge, 0))
mesh.vertices = vertices
mesh.fix_normals()

# تجهيز الخامة مع حافة خضراء ناعمة للجنب
front_img = Image.open("peas_front.jpg").convert("RGB").resize((1024, 1024))
back_img = Image.open("peas_back.jpg").convert("RGB").resize((1024, 1024))

atlas = Image.new("RGB", (2048, 1024))
atlas.paste(front_img, (0, 0))
atlas.paste(back_img, (1024, 0))

# ضبط الـ UV بحيث الحواف الجانبية تاخد لون الخلفية الثابت مش تتمد
uv = np.zeros((len(mesh.vertices), 2))
u_base = np.clip((x / width) + 0.5, 0.015, 0.985)
v_base = np.clip((y / height) + 0.5, 0.015, 0.985)

is_front = z >= 0
uv[is_front, 0] = u_base[is_front] * 0.48 + 0.01
uv[~is_front, 0] = (1.0 - u_base[~is_front]) * 0.48 + 0.51
uv[:, 1] = v_base

material = trimesh.visual.material.PBRMaterial(
    baseColorTexture=atlas,
    metallicFactor=0.05,
    roughnessFactor=0.38
)
mesh.visual = trimesh.visual.TextureVisuals(uv=uv, material=material)

mesh.export("peas_pouch.glb")
print("Done! Smooth peas_pouch.glb created.")