# OSOP - Open Structural Optimization Platform
# Copyright (c) 2026 Dr. D. Nguyen Kien. Released under the MIT License (see LICENSE).
# School of Mechanical and Automotive Engineering, Hanoi University of Industry (HaUI), Hanoi, Vietnam.
"""OSOP - Open Structural Optimization Platform.

CAD -> Mesh -> FEM -> Optimization -> Adaptive Mesh -> Results.
"""

__version__ = "0.3.0"
__author__ = "Dr. D. Nguyen Kien"
__affiliation__ = ("School of Mechanical and Automotive Engineering, "
                   "Hanoi University of Industry (HaUI), Hanoi, Vietnam")
__email__ = "d.nguyenkien@haui.edu.vn, nkdung@hotmail.com"
__copyright__ = "Copyright (c) 2026 Dr. D. Nguyen Kien"
__license__ = "MIT"


def about() -> str:
    """Return the software, author and copyright notice."""
    return (f"OSOP {__version__} - Open Structural Optimization Platform\n"
            f"Author : {__author__}\n"
            f"         {__affiliation__}\n"
            f"Email  : {__email__.replace(', ', ' or ')}\n"
            f"{__copyright__}. Released under the {__license__} License.\n"
            "The copyright belongs to the author, who is currently working at HaUI.")
