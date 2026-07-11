import h5py

def inspect_h5(file_path):
    print(f"Inspecting HDF5: {file_path}")
    with h5py.File(file_path, 'r') as f:
        keys = list(f.keys())
        print(f"Total root keys: {len(keys)}")
        
        for k in keys[:5]:
            print(f"\n--- Group/Dataset: {k} ---")
            obj = f[k]
            if isinstance(obj, h5py.Group):
                subkeys = list(obj.keys())
                print(f"  Type: Group")
                print(f"  Number of subkeys: {len(subkeys)}")
                print(f"  Subkeys sample: {subkeys[:5]}")
                for sk in subkeys[:2]:
                    sub_obj = obj[sk]
                    if isinstance(sub_obj, h5py.Dataset):
                        print(f"    {sk} -> Dataset shape: {sub_obj.shape}, dtype: {sub_obj.dtype}")
                    else:
                        print(f"    {sk} -> {type(sub_obj)}")
            elif isinstance(obj, h5py.Dataset):
                print(f"  Type: Dataset")
                print(f"  Shape: {obj.shape}, dtype: {obj.dtype}")

if __name__ == "__main__":
    inspect_h5(r"E:\Thesis\experiment\data\combined_dataset_100hz.hdf5")
