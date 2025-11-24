import math

def angleFind(p1, p2, p3):
    v1 = [(p1.x - p2.x), (p1.y - p2.y)]
    v2 = [(p3.x - p2.x), (p3.y - p2.y)]
    
    dot = v1[0]*v2[0] + v1[1]*v2[1]
    
    mag1 = math.sqrt(v1[0]**2 + v1[1]**2)
    mag2 = math.sqrt(v2[0]**2 + v2[1]**2)

    if mag1 == 0 or mag2 == 0:
        return 0

    cos_angle = dot / (mag1 * mag2)
    cos_angle = max(min(cos_angle, 1), -1)

    angle = math.degrees(math.acos(cos_angle))
    return angle


def normalize_z(z, lshoulder, rshoulder):
    # compute shoulder width in normalized coordinate space
    dx = lshoulder.x - rshoulder.x
    dy = lshoulder.y - rshoulder.y
    dz = (lshoulder.z - rshoulder.z)
    shoulder_dist = math.sqrt(dx*dx + dy*dy + dz*dz)
    
    if shoulder_dist == 0:
        shoulder_dist = 1e-6

    return z / shoulder_dist
