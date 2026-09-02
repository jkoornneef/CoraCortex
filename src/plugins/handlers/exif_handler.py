class PhotoExifHandler:
    """Specialized in getting GPS and Date from images."""
    def handle(self, item):
        # Extract EXIF
        return ProcessedResult(text=f"Photo at {lat}, {lon}", metadata={"lat": lat, "lon": lon})

    