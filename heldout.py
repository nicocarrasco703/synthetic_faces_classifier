# tomar 100 fotos real y 100 fotos fake del test_dataset
import kagglehub
import os
import random
import shutil


HELD_OUT_DIR = "dataset"
RANDOM_SEED = 100

random.seed(RANDOM_SEED)


def copiar_imagenes(src_dir, path_dir, n_samples=-1, shuffle=False, seed=RANDOM_SEED):
    images = os.listdir(src_dir)
    n_samples = n_samples if n_samples > 0 else len(images)
    if shuffle:
        random.seed(seed)
        random.shuffle(images)
    selected_images = images[:n_samples]
    for img in selected_images:
        src_path = os.path.join(src_dir, img)
        shutil.copy(src_path, path_dir)


def build_held_out(data_dir, held_out_dir, n_samples=-1):
    os.makedirs(held_out_dir, exist_ok=True)
    copiar_imagenes(data_dir, held_out_dir, n_samples)


if __name__ == "__main__":
    os.makedirs(HELD_OUT_DIR, exist_ok=True)

    dataset_path = kagglehub.dataset_download("xhlulu/140k-real-and-fake-faces")
    test_dir = os.path.join(dataset_path, "real_vs_fake", "real-vs-fake", "test")

    real_test_dir = os.path.join(test_dir, "real")
    fake_test_dir = os.path.join(test_dir, "fake")

    build_held_out(real_test_dir, os.path.join(HELD_OUT_DIR, "reales"), 100)
    build_held_out(fake_test_dir, os.path.join(HELD_OUT_DIR, "sintéticas"), 100)