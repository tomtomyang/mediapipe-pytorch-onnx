import numpy as np
import json

anchors = np.load('anchors_face_back.npy')
with open('anchors_face_back.json', 'w') as f:
    json.dump(anchors.tolist(), f)

anchors = np.load('anchors_face.npy')
with open('anchors_face.json', 'w') as f:
    json.dump(anchors.tolist(), f)
