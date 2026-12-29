import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from core.res_unet import ResUnet
from utils.metrics import BCEDiceLoss

class Horses(Dataset):
    def __init__(self, split):
        self.masks = sorted(Path("data", split, "mask_crop").glob("*.jpg"))
        assert len(self.masks) == {"train":262, "valid":65}[split]

    def __len__(self):
        return len(self.masks)

    def __getitem__(self, index):
        mask = self.masks[index]
        with Image.open(mask.parent.parent / "input_crop" / mask.name) as image:
            x = torch.from_numpy(np.array(image.convert("RGB"))).permute(2,0,1).float().div_(255)
        with Image.open(mask) as label:
            y = torch.from_numpy(np.array(label.convert("L")) >= 128).unsqueeze(0).float()
        return x,y

def main():
    torch.manual_seed(42)
    model = ResUnet(3).cuda()
    loss_fn = BCEDiceLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    schedule = torch.optim.lr_scheduler.StepLR(optimizer,20,0.1)
    loaders = [DataLoader(Horses(s),batch_size=16,shuffle=(s=="train"),num_workers=2,persistent_workers=True,pin_memory=True) for s in ("train","valid")]
    best = -1
    for epoch in range(1,76):
        start = time.monotonic()
        for training, loader in zip((True,False),loaders):
            model.train(training)
            total_loss = total_dice = 0
            with torch.set_grad_enabled(training):
                for x,y in loader:
                    x,y = x.cuda(non_blocking=True),y.cuda(non_blocking=True)
                    if training:
                        optimizer.zero_grad(set_to_none=True)
                    p = model(x)
                    loss = loss_fn(p,y)
                    if training:
                        loss.backward()
                        optimizer.step()
                    else:
                        pred = p >= 0.5
                        intersection = (pred*y).sum((1,2,3))
                        total_dice += ((2*intersection+1)/(pred.sum((1,2,3))+y.sum((1,2,3))+1)).sum().item()
                    total_loss += loss.item()*len(x)
            if training:
                train_loss = total_loss/len(loader.dataset)
        dice = total_dice/len(loader.dataset)
        schedule.step()
        state = dict(epoch=epoch,state_dict=model.state_dict(),optimizer=optimizer.state_dict(),scheduler=schedule.state_dict(),val_dice=dice)
        for name in (["last","best"] if dice>best else ["last"]):
            path = Path(name+".pt")
            torch.save(state,path.with_suffix(".tmp"))
            path.with_suffix(".tmp").replace(path)
        best=max(best,dice)
        print(f"epoch={epoch}/75 seconds={time.monotonic()-start:.2f} train_loss={train_loss:.4f} val_loss={total_loss/len(loader.dataset):.4f} val_dice={dice:.4f}",flush=True)

if __name__ == "__main__":
    main()
