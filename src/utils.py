import glob
import pandas as pd
import os

def get_data_dataframe(data_dir):
    mask_files = glob.glob(os.path.join(data_dir, '**', '*_mask.tif'), recursive=True)

    data_list = []

    for mask_path in mask_files:
        image_path = mask_path.replace('_mask.tif', '.tif')
        if os.path.exists(image_path):
            data_list.append({
                "image_path": image_path,
                "mask_path": mask_path
            })
    
    df = pd.DataFrame(data_list)
    print(f"Dataset mapeado com sucesso: {len(df)} pares de imagem/máscara encontrados.")
    return df