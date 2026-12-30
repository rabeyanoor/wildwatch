import numpy as np
from PIL import Image

from wildwatch.detect import CROP, crop
from wildwatch.species import combine


def test_crop_is_square_and_centred():
    a = np.zeros((300, 400, 3), np.uint8)
    a[100:140, 200:240] = 255
    c = np.array(crop(Image.fromarray(a), (0.5, 100 / 300, 0.6, 140 / 300)))
    assert c.shape == (CROP, CROP, 3)
    assert c[CROP // 2, CROP // 2].min() > 250 and c[2, 2].max() < 5


def test_crop_at_the_edge_does_not_fail():
    assert crop(Image.new("RGB", (100, 80)), (0.9, 0.9, 1.0, 1.0)).size == (CROP, CROP)


def test_no_box_means_empty():
    assert combine(np.zeros((0, 4)), 0.0, 3).tolist() == [1, 0, 0, 0]


def test_two_weak_sightings_add_up_and_false_alarms_multiply():
    p = np.array([[0.4, 0.6, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0]])
    np.testing.assert_allclose(combine(p, 0.0, 3), [0.2, 0.8, 0, 0])


def test_vehicle_is_a_car():
    assert combine(np.zeros((0, 4)), 0.9, 3).argmax() == 3


def test_split_forward_equals_the_whole_network():
    import torch

    from wildwatch.species import forward, network

    net = network(5, pretrained=False).eval()
    x = torch.randn(1, 3, CROP, CROP)
    with torch.no_grad():
        torch.testing.assert_close(forward(net, x, 8), net(x))
