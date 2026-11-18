import os
import numpy as np

rng = np.random.default_rng(42)
np.set_printoptions(
    threshold=np.inf,
    linewidth=200,
    precision=1,
    suppress=True
)

def generate_ball_image(r: int, size: int) -> tuple[np.ndarray, np.ndarray]:
    y, x = np.indices((size, size))
    ball_coordinates = rng.uniform(r + 0.5, size - 1 - r - 0.5, size=2).astype(np.float32)

    distances = np.hypot(x - ball_coordinates[0], y - ball_coordinates[1])

    conditions = [
        distances < r - 0.5,
        distances < r + 0.5,
    ]

    choices = [
        1,
        r + 0.5 - distances,
    ]

    image = np.select(conditions, choices, default=0.0).astype(np.float32)

    return image, ball_coordinates
    
    

def generate_ball_dataset():
    r = 4
    size = 32
    data_image = []
    data_coordinates = []
    for _ in range(0, 22000):
        image, coordinates = generate_ball_image(r, size)
        data_image.append(image)
        data_coordinates.append(coordinates)
    images_dataset = np.stack(data_image)
    coordinates_dataset = np.stack(data_coordinates)

    print("Dataset generated - image_dataset:", images_dataset.shape, "- ball coordinate dataset:", coordinates_dataset.shape)
    print()
    os.makedirs("data", exist_ok=True)
    np.savez("data/train_dataset.npz", images_dataset=images_dataset[:20000], coordinates_dataset=coordinates_dataset[:20000], r=r, size=size)
    np.savez("data/validation_dataset.npz", images_dataset=images_dataset[20000:], coordinates_dataset=coordinates_dataset[20000:], r=r, size=size)
    print("Dataset saved at: data/train_dataset.npz, data/validation_dataset.npz")
    return images_dataset, coordinates_dataset

if __name__ == "__main__":
    generate_ball_dataset()
