from django.db import models

class Uploads(models.Model):
    in_image = models.ImageField(upload_to='input_images/')
    out_image = models.ImageField(upload_to='output_images/', null=True, blank=True)

    def __str__(self):
        return str(self.in_image)
