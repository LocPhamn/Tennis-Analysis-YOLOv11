
def convert_pixel_distance_to_meters(pixel_distance , reference_height_in_meters, reference_height_in_pixels):
    return (pixel_distance / reference_height_in_pixels) * reference_height_in_meters

def convert_meter_distance_to_pixels(meter , reference_height_in_meters, reference_height_in_pixels):
    return (meter / reference_height_in_meters) * reference_height_in_pixels