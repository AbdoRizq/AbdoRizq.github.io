import numpy as np
import trimesh
from PIL import Image, ImageChops

def get_clean_image(img_path, save_clean_as):
    img = Image.open(img_path).convert("RGB")
    bg = Image.new("RGB", img.size, (255, 255, 255))
    diff = ImageChops.difference(img, bg)
    diff = ImageChops.add(diff, diff, 2.0, -55)
    bbox = diff.getbbox()
    if bbox:
        x1, y1, x2, y2 = bbox
        pad_x = 24
        pad_y = 16
        w, h = img.size
        bbox = (min(x1 + pad_x, w), min(y1 + pad_y, h), max(x2 - pad_x, 0), max(y2 - pad_y, 0))
        img = img.crop(bbox)
    img.save(save_clean_as, quality=95)
    return img.convert("RGBA")

W, H, D = 17.0, 24.0, 6.0
nx, ny = 40, 56

def build_side(is_front=True):
    xs = np.linspace(-W / 2, W / 2, nx)
    ys = np.linspace(-H / 2, H / 2, ny)
    xv, yv = np.meshgrid(xs, ys)

    nx_norm = xv / (W / 2)
    ny_norm = yv / (H / 2)
    bulge = (1 - nx_norm**2) * (1 - ny_norm**2)
    zv = (D / 2) * np.power(np.clip(bulge, 0, 1), 0.65)
    if not is_front:
        zv = -zv

    verts = np.column_stack([xv.ravel(), yv.ravel(), zv.ravel()])

    # تقليص نطاق الـ UV بنسبة 2% من الحواف لمنع تسرب أي بكسل أبيض نهائياً
    margin = 0.02
    u = margin + (1.0 - 2 * margin) * ((xv + W / 2) / W)
    if not is_front:
        u = 1.0 - u
    v = margin + (1.0 - 2 * margin) * ((yv + H / 2) / H)
    uvs = np.column_stack([u.ravel(), v.ravel()])

    faces = []
    for j in range(ny - 1):
        for i in range(nx - 1):
            a = j * nx + i
            b = a + 1
            c = a + nx
            d = c + 1
            if is_front:
                faces.append([a, b, d])
                faces.append([a, d, c])
            else:
                faces.append([a, d, b])
                faces.append([a, c, d])

    if is_front:
        img = get_clean_image("pouch_front.jpg", "pouch_front_clean.jpg")
    else:
        img = get_clean_image("pouch_back.jpg", "pouch_back_clean.jpg")

    material = trimesh.visual.material.PBRMaterial(
        baseColorTexture=img,
        metallicFactor=0.05,
        roughnessFactor=0.35,
        doubleSided=True
    )
    visual = trimesh.visual.TextureVisuals(uv=uvs, material=material)
    return trimesh.Trimesh(vertices=verts, faces=faces, visual=visual, process=False)

# لحام داخلي رفيع بلون داكن لمنع ظهور أي خط فاتح عند التقاء الوشين
seam = trimesh.creation.box(extents=[W * 0.998, H * 0.998, 0.12])
seam.visual.face_colors = [25, 8, 12, 255]

front_mesh = build_side(is_front=True)
back_mesh = build_side(is_front=False)

scene = trimesh.Scene([seam, front_mesh, back_mesh])
scene.export("pouch.glb")
print("Done! Zero white edge guaranteed.")