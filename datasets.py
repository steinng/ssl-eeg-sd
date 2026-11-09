import os
import torch
from torch.utils.data import Dataset
from torch.utils.data import DataLoader

label2class = label2class = {'bckg' : 0, 'seiz' : 1}

def print_segment_stats(segments, labeled=False):
    get_patient_list = lambda lst : list(set({s[4].replace('.edf','')[-18:-10] for s in lst}))
    print(f"   Number of patients {len(get_patient_list(segments)):d}")
    print(f"   Segments:", len(segments))
    if labeled:
        idx_seiz = [i for i, s in enumerate(segments) if s[3] == 'seiz']
        idx_nonseiz = [i for i, s in enumerate(segments) if s[3] == 'bckg']
        print("      Seizure:    ", len(idx_seiz))
        print("      Non-seizure:", len(idx_nonseiz))

def expand_segments(segments, segment_duration):
    # Cut seiz/bcgk segments in test/validation set into consecutive blocks of min_segment_duration
    # in order to evaluate the whole dataset (not used during training)
    expanded_segments=[]
    for label in ['bckg', 'seiz']:
        for i, s in enumerate(segments):
            if s[3] == label:
                t_start = s[0] # invariant
                t_end = s[1] # invariant
                b_start = 0
                while t_start + b_start + segment_duration <= t_end:
                    es = (t_start, t_end, b_start, s[3], s[4])
                    expanded_segments.append(es)
                    b_start += segment_duration
    return expanded_segments

class TUHDataset(Dataset):
    def __init__(self, file_path, dataset, segments, segment_duration, sampling_rate,
                 cache=None, random_crop=False, paired_mode=False, transforms=None):
        self.file_path = file_path
        self.dataset = dataset
        self.segments = segments
        assert(isinstance(segment_duration, float))
        self.segment_duration = segment_duration
        #assert(isinstance(sampling_rate, float))
        self.sampling_rate = sampling_rate
        self.random_crop = random_crop
        self.paired_mode = paired_mode
        self.MAX_DISTANCE = torch.inf # Max distance between two "views" - TODO: Test systematically
        self.transforms = transforms
        if cache is None:
            self.max_cache_size = 0
        elif cache == 'inf':
            self.max_cache_size = 50E9 # Number of elements (2 bytes per element)
        else:
            self.max_cache_size = cache # Max number of samples stored in the cache on each worker
        self.cache_size = 0
        self.file_cache = {}

    def __len__(self):
        return len(self.segments)

    def __getitem__(self, idx):
        edf_file = self.segments[idx][4]
        if edf_file[-4:].lower()=='.edf':
            # TUH_EEG segments are arranged slightly differently than TUSZ (legacy issue)
            edf_file = edf_file[:-4]
        istart = int(self.segments[idx][0]*self.sampling_rate) # Filename
        if self.dataset == 'tusz':
            label = label2class[self.segments[idx][3]]
            #torch_file = edf_file[14:-4].replace('/','_') + f'_istart_{istart:d}_label{label:d}.pt'
            torch_file = edf_file + f'_istart_{istart:d}_label{label:d}.pt'
        else:
            label = -1
            #torch_file = edf_file[0:4] + '/' + edf_file[18:-4].replace('/','_') + f'_istart_{istart:d}.pt'
            torch_file = edf_file[0:3] + '/' + edf_file[18:].replace('/','_') + f'_istart_{istart:d}.pt'

        # Caching
        if torch_file in self.file_cache:
            data = self.file_cache[torch_file]
        else:
            data = torch.load(os.path.join(self.file_path, torch_file))
            if self.cache_size + torch.numel(data) < self.max_cache_size:
                if (data.dtype == torch.float32):
                    # THINK: Make sure all files are stored in (appropriate) 16-bit format
                    assert False
                    data = data.to(torch.float16)
                self.file_cache[torch_file] = data
                self.cache_size += torch.numel(data)
        assert(data.shape[1] >= self.sampling_rate*self.segment_duration)

        # Random cropping
        n_samples = int(self.sampling_rate*self.segment_duration)
        data2 = None
        if self.random_crop:
            istart = int(torch.rand(1)*(data.shape[1] - n_samples))
            if self.paired_mode:
                lb = max(0, istart - (self.MAX_DISTANCE + n_samples))
                ub = min(data.shape[1] - n_samples, istart + (self.MAX_DISTANCE + n_samples))
                istart2 = int(lb + torch.rand(1)*(ub - lb))
                data2 = data[:, istart2:(istart2 + n_samples)]
        else:
            # Starting point of segment is fixed (obsolete)
            assert not self.paired_mode # Not implemented for paired-mode yet
            b_start = self.segments[idx][2]
            istart = int(b_start*self.sampling_rate)
        data1 = data[:, istart:(istart + n_samples)]
        assert(data1.shape[1] == self.sampling_rate*self.segment_duration)
        if data1.dtype != torch.float32:
            data1 = data1.to(torch.float32)
        if self.paired_mode and data2.dtype != torch.float32:
            data2 = data2.to(torch.float32)

        # Data augmentation
        if self.transforms:
            data1 = self.transforms(data1)
            if self.paired_mode:
                data2 = self.transforms(data2)

        if self.paired_mode:
            return data1, data2, label, idx
        else:
            return data1, label, idx

    def clear_cache():
        self.file_cache.clear()
        self.cache_size = 0

class EvalDataset(Dataset):
    # Base class for TUHEvalDataset and SienaEvalDataset
    # Sliding window evaluation

    def __init__(self, dataset_path, segments, segment_duration, t_shift, sampling_rate):
        self.segments = segments
        self.segment_duration = segment_duration
        self.t_shift = t_shift
        self.sampling_rate = sampling_rate
        self.dataset_path = dataset_path
        self.X, self.y = [], []
        self.cache = None
        self.total_blocks = 0
        self.dataset = None
        for s in segments:
            self.total_blocks = max(self.total_blocks, s[3][1])

    def __len__(self):
        return self.total_blocks

    def __getitem__(self, idx):
        # THINK: Can use binary search to locate (patient-session-test) from idx
        found = False
        for i in range(len(self.segments)):
            if idx >= self.segments[i][3][0] and idx < self.segments[i][3][1]:
                if self.cache != self.segments[i][3]:
                    # We only cache a single recording at a time
                    self.X, self.y = [], []
                    for e in self.segments[i][4]:
                        istart = int(e[0]*self.sampling_rate) # Part of the filename
                        label = label2class[e[2]]
                        torch_file = self._getfilename(self.segments[i]) \
                                            + f'_istart_{istart:d}_label{label:d}.pt'
                        data = torch.load(os.path.join(self.dataset_path, torch_file))
                        self.X.append(data)
                        self.y += [label]*int(data.shape[1] / self.sampling_rate)
                    self.X = torch.concatenate(self.X, axis=1)
                    self.y = torch.tensor(self.y)
                    self.cache = self.segments[i][3]
                offset = (idx - self.segments[i][3][0])*self.t_shift
                ipos = int(offset*self.sampling_rate)
                data = self.X[:, ipos:ipos + int(self.segment_duration*self.sampling_rate)]
                # Majority of (1 sec) labels determines block label
                if torch.mean(1.0*self.y[offset:offset + int(self.segment_duration)]) >= 0.5:
                    label = 1
                else:
                    label = 0
                assert(data.shape[1] == int(self.segment_duration*self.sampling_rate))
                found = True
                break
        assert(found)
        rec_id = self._getfilename(self.segments[i])
        seg = (ipos, ipos + self.segment_duration*self.sampling_rate, 0, label, rec_id) # THINK: No need to return the label twice!
        return data.to(torch.float32), label, seg

    def clear_cache():
        self.cache = None
        self.X, self.y = [], []
    
    def _getfilename(self, segment):
        assert False # Implemented by inherited classes


class TUHEvalDataset(EvalDataset):
    def __init__(self, dataset_path, segments, segment_duration, t_shift, sampling_rate):
        self.dataset = "TUH"
        super().__init__(dataset_path, segments, segment_duration, t_shift, sampling_rate)
        
    def _getfilename(self, segment):
        torch_file = segment[1][5:] + '_' + segment[0] + '_'  + segment[1][0:4] + '_'  + segment[2]
        return torch_file


class SienaEvalDataset(EvalDataset):
    def __init__(self, dataset_path, segments, segment_duration, t_shift, sampling_rate):
        self.dataset = "Siena"
        super().__init__(dataset_path, segments, segment_duration, t_shift, sampling_rate)
        
    def _getfilename(self, segment):
        torch_file = segment[0] + '-' + segment[1]
        return torch_file

class SeizeIT1EvalDataset(EvalDataset):
    def __init__(self, dataset_path, segments, segment_duration, t_shift, sampling_rate):
        self.dataset = "SeizeIT1"
        super().__init__(dataset_path, segments, segment_duration, t_shift, sampling_rate)
        
    def _getfilename(self, segment):
        torch_file = segment[0] + '_' + segment[1]
        return torch_file

