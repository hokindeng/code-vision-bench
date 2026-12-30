"""Pinned public scoring references; fetched separately, never silently updated."""
import json

REFERENCES = json.loads(r'''
{
  "davis": {
    "commit": "ac7c43fca936f9722837b7fbd337d284ba37004b",
    "files": {
      "LICENSE": "2d7b036336574a44060c3edbf9b24735ba8336fe30c129ebc25f979e9dcc1e7e",
      "README.md": "e975e910e774653a36a4ff6fbc13494db25990b4de08138830c907fb21216cff",
      "davis2017/davis.py": "1dac38d2c90d0e3313aaa7a5a33dfd5c138d8f8684e488c68b0742aa12feab6a",
      "davis2017/evaluation.py": "4757da54091a85c98d1b97c2f4f5d85405c6927bbed787d9ced846bc3f03fbc7",
      "davis2017/metrics.py": "a71bfb6d2da563ebf50251bda9876cf0b4b6193842543b0a3a286190529e26be",
      "davis2017/utils.py": "df2347214b32484f9b1e2bd7cc6ab09ab7c5040bb279eb7faf99fd19546032b5"
    },
    "license": "BSD-3-Clause",
    "repository": "davisvideochallenge/davis2017-evaluation"
  },
  "depth": {
    "commit": "4f5ae23172ba60fd7bc11ef671cca678842c7072",
    "files": {
      "LICENSE": "43070e2d4e532684de521b885f385d0841030efa2b1a20bafb76133a5e1379c1",
      "benchmark/README.md": "45a15c0213c5eea0f7f755ade0f490e825194f7e9dae5cb63f147e36d72a24eb",
      "benchmark/dataset_extract/dataset_extract_bonn.py": "6bbcd75f0067f79815babecc406c1b438a136e161fcf326563f0cccd60b2288b",
      "benchmark/dataset_extract/eval_utils.py": "a6fd1ca2744e123b5c8f9fe8cc1d2d7af0e887c623fa46da1a8a714d452645cf",
      "benchmark/eval/eval.py": "d6bf7d1531a493c3a06261e8fec8f19f9849539004fac7c6d4580025664f8756",
      "benchmark/eval/metric.py": "08cb8766b15571e7560bc7f3cf70e609aa084f5a2f9d2cdf495c1b685a66cd05"
    },
    "license": "Apache-2.0",
    "repository": "DepthAnything/Video-Depth-Anything"
  },
  "flow": {
    "commit": "51489304db6e75fbdd9ff64d4656c1d120b5a673",
    "files": {
      "README.md": "bf1b925ac3bf4ecd471c06bd39dfae57c57c8fdac06404310c6fb7fecf2a916f",
      "core/datasets_multiframes.py": "d2a28399974fe35959557377a9145eeaef43a42a4d998f55197a416d2b83ce20",
      "core/utils/frame_utils.py": "ef3b214054e581700451215a72bb4fed202588c8d66483c90249127b6305d9d0",
      "evaluate_BOFNet.py": "60212d0615d17b6dce04ffdb88efe29faebf22abb73e2dae170a6cbcbedb26ec",
      "evaluate_MOFNet.py": "f35193024aea3fcac6733a04ebaf05f1a5b266b309695636cfbf0f6edb53f9c6"
    },
    "license": "not-specified-upstream",
    "repository": "XiaoyuShi97/VideoFlow"
  },
  "lasot": {
    "commit": "95bf38ae4f75965739546ae1fd7d5556dfc6e5c6",
    "files": {
      "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
      "README.md": "8705612cd557862fc64bb439c26d937059a19a5223707427884fbaf4c8e62c56",
      "run_tracker_performance_evaluation.m": "194408da8d040a50edeedd75d8e03a26671e77abc4f0c9b18aa28a9d0c599cc2",
      "sequence_evaluation_config/testing_set.txt": "11709952a85f42307ffe7a8952378169d9bf026ec904099f040f0de40db5434e",
      "utils/calc_rect_int.m": "3505d9f381c7dda085d09201288662a71de9a71effaefc4766bc634b5553ad7c",
      "utils/calc_seq_err_robust.m": "8154864ad611d08d85c0252ff89c20f811fa5d4e2692622b64e96ebefd598ea7",
      "utils/eval_tracker.m": "c0282a410a96352edd1c8ca899edf99606be8e2dd919b7381d50f2ec63ce6bd8",
      "utils/plot_draw_save.m": "c752663c5323bcf69bd95a44289df13116bfa558cb45a7ed95be4e7b54926d07"
    },
    "license": "Apache-2.0",
    "repository": "HengLan/LaSOT_Evaluation_Toolkit"
  },
  "qvhighlights": {
    "commit": "b7e553ac3b0c898ee6b85e03ee507c064eab89ca",
    "files": {
      "LICENSE": "7e46ea42ece13fd153d63c72bef744b1ec0a378dcf008b075b8a989e640825eb",
      "data/LICENSE": "9e502ba75fd0fd30cea5497b438a4bc12f07f02bc932a7a6041fd6a18b8f46a0",
      "standalone_eval/README.md": "1ccd9453a1ab6e9962185191e2d391bdbd70b28f34ae359a125e36555fe101a0",
      "standalone_eval/eval.py": "679e43d8f83ca08a682dbe2e4e3f4629ddc2e6911981bcd0c0e54cf1c0cfabca",
      "standalone_eval/utils.py": "7cb2f9733ffb3fe22d0b4044ef7ba82679b85972a3e7e0ac88b3eee44904d637"
    },
    "license": "MIT",
    "repository": "jayleicn/moment_detr"
  },
  "repcount": {
    "commit": "68bdd4daa60ed7c3174a7f6bf86f6537b6fa0979",
    "files": {
      "LICENSE": "ae5e6184c04d6c36e58a8f1c875f3dd3ab4a25a5884ccf41d40bad2dd634a111",
      "README.md": "7071280209dffd99a750b461b79b09c60554e1f3c16b0c93884d2205279c9eb7",
      "dataset/RepCountA_Loader.py": "1dd6cdd85aa532f36789316c8c98d6863dc0097a9cbe6a2290cd60b3e6b4f3da",
      "test.py": "2157d808f787317f6431ce439917e3d9973ca69feb12d61b641a9a02305f9995",
      "testing/test_looping.py": "9449f96503145c12681ca4f6e00400304ae515be3874e25c180b56a471f1ba22"
    },
    "license": "Apache-2.0",
    "repository": "SvipRepetitionCounting/TransRAC"
  },
  "tapvid": {
    "commit": "ceedd60bb9f6c9f7c74796e4445aff6c6ddf7c9b",
    "files": {
      "LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
      "tapnet/tapvid/README.md": "84ca048bc030bf2c0a2849a32ffaf3649166960a1a09faf7c0b1f930b3d0d326",
      "tapnet/tapvid/evaluation_datasets.py": "90cd01e53e23f6d489d3a6cd840cfd93fed4c1a6f4a0dfd373933cc164f0e570"
    },
    "license": "Apache-2.0",
    "repository": "google-deepmind/tapnet"
  },
  "trackeval": {
    "commit": "12c8791b303e0a0b50f753af204249e622d0281a",
    "files": {
      "LICENSE": "f7e548c5729e464d878dd4abf691e323bbea028a756d08395d88b83e43dd2d86",
      "tests/test_metrics.py": "f158944b9845f1a2a627cd0b9ec661a2d2f74cbffdd37493b6e70b6c0b74cfda",
      "trackeval/_timing.py": "62e60638efc675bccc35c7da65158f0f19ce31f332121efe7cc748bd92ad2b30",
      "trackeval/datasets/_base_dataset.py": "9094b50490b5567ed6f22cac6aa6ec969f4d467d4d28515546e0b875ffe976f5",
      "trackeval/datasets/mot_challenge_2d_box.py": "d636323991fa30e183acd898d89e26e3be04f8000b56c3f2f45b9940315af54f",
      "trackeval/metrics/_base_metric.py": "dac8b87bf3801269aa280b1cf91184f483de4f4e5c158bd07a4b1733b1a5722b",
      "trackeval/metrics/hota.py": "c582255c3d36bdb49c3ceeb2a5bd912cee009190dfcfe465b4173d03aaa97d6a",
      "trackeval/metrics/identity.py": "e76b1bdcbf5b193662431596a984cf70a5be32e903eb5f2a3d9921b4762f93ba",
      "trackeval/utils.py": "c082ecfbb5061619642b82a034454022806f8e870f774e54dbfbdacaaf097132"
    },
    "license": "MIT",
    "repository": "JonathonLuiten/TrackEval"
  },
  "trajectory": {
    "commit": "a5e6cd04f6f0beb4a5d7b99e5fade7992f3697f0",
    "files": {
      "LICENSE": "8ceb4b9ee5adedde47b31e975c1d90c73ad27b6b165a1dcd80c7c545eb65b903",
      "evo/__init__.py": "5b701a98428b4d64ddbe3ade04756925ae8b4306bbf278374af2a390db5748c2",
      "evo/core/geometry.py": "9cd18dea3fbfeaeffa5e2548cb1046f60e90c07b342b0d877a63d313dcf92282",
      "evo/core/metrics.py": "af04d482caa623d77d5ac26dce4eec11841afcb24f32b959942d45675b4a5586",
      "evo/core/sync.py": "6e22063078119cc13dd53ca3f1dcc13336ee6c65bc92aec9b67a7938d9006aca",
      "test/tum_benchmark_tools/associate.py": "07def27dc342424c1f8c6b78871d457f7455ad2362b8e4500de1af8b66e6632a",
      "test/tum_benchmark_tools/evaluate_ate.py": "e069eebe26d961590688bec126dfee5da89eb051823af0c2e8a1dd74060e9dfa",
      "test/tum_benchmark_tools/evaluate_rpe.py": "f3c07dc6cd631eca23b0d185379ecf958e9dff4e5c3b148b190940d8890b63c3"
    },
    "license": "GPL-3.0-or-later",
    "repository": "MichaelGrupp/evo"
  }
}
''')

TASK_REFERENCE = {
    'V01': 'davis', 'V02': 'lasot', 'V03': 'trackeval',
    'V04': 'tapvid', 'V05': 'flow', 'V06': 'depth',
    'V07': 'trajectory', 'V08': 'repcount', 'V09': 'qvhighlights',
}

# Dataset-author command/config, checked separately from the metric kernels.
REFERENCES['dancetrack'] = {
    'repository': 'DanceTrack/DanceTrack',
    'commit': '44057dcc07e4bf6bcad2e6888c9d83ec63d4b1a3',
    'license': 'MIT (vendored TrackEval); README license not separately specified',
    'files': {
        'README.md': '7997e05579642e07eba3dcf35021b2425898561f4c27e4bdb1aebb8bc811b65f',
        'TrackEval/trackeval/datasets/mot_challenge_2d_box.py': '407e087116462bc531d6a271282463c67c650d5ccba399e842fdff132cd47dd8',
        'TrackEval/scripts/run_mot_challenge.py': 'dae02aed9d617aa650454930ba3af743e3904ece9c8ec8d32b3a1eede2d6f5dc',
    },
}
