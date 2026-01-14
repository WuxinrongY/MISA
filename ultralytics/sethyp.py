import torch
# def getHYP(device, nc):
#     hyp = {
#         'auxtype': 'v5', # v5==anchor-based v8==anchor-free
#         'fl_gamma': 0.0,  # focal loss gamma (efficientDet default is gamma=1.5)
#         'obj_pw': 1.0,  # obj BCE loss positive_weight
#         'cls_pw': 1.0,  # cls BCE loss positive_weight
#         'na': 3,  # number of anchors
#         'nc': nc,  # number of classes
#         'nl': 3,  # number of detection layers

#         'stride': [8, 16, 32],  # detection layer stride
#         'anchor_t': 4.0,  # anchor-multiple threshold
#         'label_smoothing': 0.0,  # label smoothing

#         # v8 anchor-free
#         'reg_max': 16,  # max regression range
#         'no': 16 * 4 + nc,  # number of outputs

#     }

#     if hyp['auxtype'] == 'v5':
#         hyp['box'] = 0.05  # scale to layers
#         hyp['cls'] = 0.0625  # scale to classes and layers
#         hyp['obj'] = 1.0  # scale to image size and layers
#         # visdrone
#         anchors = [[3, 5, 4, 9, 8, 7], [8, 15, 16, 9, 16, 21], [33, 17, 29, 37, 61, 63]],  # number of detection layers
#         # 7,5, 6,10, 12,6, 9,9, 15,8, 9,14, 15,13, 15,22, 32,25 aitod
#         # anchors = [[7,5, 6,10, 12,6], [9,9, 15,8, 9,14], [15,13, 15,22, 32,25]]
#         hyp['anchors'] = torch.tensor(anchors).float().view(hyp['nl'], -1, 2).to(device)  # tensor of anchor shapes
#         for i in range(hyp['nl']):
#             hyp['anchors'][i] /= hyp['stride'][i]  # anchor relative to stride
#     elif hyp['auxtype'] == 'v8':
#         hyp['box'] = 7.5
#         hyp['cls'] = 0.5
#         hyp['dfl'] = 1.5
    
#     return hyp

def getHYP(device, nc):
    hyp = {
        'auxtype': 'v5', # v5==anchor-based v8==anchor-free
        'fl_gamma': 0.0,  # focal loss gamma (efficientDet default is gamma=1.5)
        'obj_pw': 1.0,  # obj BCE loss positive_weight
        'cls_pw': 1.0,  # cls BCE loss positive_weight
        'na': 3,  # number of anchors
        'nc': nc,  # number of classes
        'nl': 4,  # number of detection layers

        'stride': [4, 8, 16, 32],  # detection layer stride
        'anchor_t': 4.0,  # anchor-multiple threshold
        'label_smoothing': 0.0,  # label smoothing

        # v8 anchor-free
        'reg_max': 16,  # max regression range
        'no': 16 * 4 + nc,  # number of outputs
    }
    if hyp['auxtype'] == 'v5':
        hyp['box'] = 0.05  # scale to layers
        hyp['cls'] = 0.0625  # scale to classes and layers
        hyp['obj'] = 1.0  # scale to image size and layers
        anchors = [[5,6, 8,14, 15,11], [10,13, 16,30, 33,23], [30,61, 62,45, 59,119], [116,90, 156,198, 373,326]]
        hyp['anchors'] = torch.tensor(anchors).float().view(hyp['nl'], -1, 2).to(device)  # tensor of anchor shapes
        for i in range(hyp['nl']):
            hyp['anchors'][i] /= hyp['stride'][i]  # anchor relative to stride
    elif hyp['auxtype'] == 'v8':
        hyp['box'] = 7.5
        hyp['cls'] = 0.5
        hyp['dfl'] = 1.5
    return hyp