import os
def load_code_files(folder):
    files_data=[]
    for root,dirs,files in os.walk(folder):
        for name in files:
            if name.endswith(".py"):
                path=os.path.join(root,name)
                with open(path,"r",encoding="utf-8") as f:
                    content=f.read()
                    files_data.append({"path":path,"content":content})
    return files_data
if __name__ == "__main__":
    folder = "requests/src"

    if not os.path.exists(folder):
        print("Folder not found:", folder)
        print("Current location:", os.getcwd())
    else:
        data = load_code_files(folder)
        print("Total files found:", len(data))

        if len(data) > 0:
            print("First file path:", data[0]["path"])
            print("First 200 characters:")
            print(data[0]["content"][:200])