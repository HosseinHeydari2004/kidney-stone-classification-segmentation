export type ModelStatus={status:string;checkpoint:string;checkpoint_present:boolean;error?:string;metadata?:Record<string,unknown>};
export type Health={status:string;device:string;runtime_available:boolean;models:Record<string,ModelStatus>;threshold:number;threshold_source:string;input_size:number[];target_layers:Record<string,string>};
export type Base={original:string;model:Record<string,unknown>;device:string};
export type Classification=Base & {predicted_class:string;confidence:number;probabilities:Record<string,number>};
export type Region={id:number;bbox:number[];pixels:number;centroid:number[]};
export type Segmentation=Base & {mask:string;overlay:string;contours:string;boxes:string;regions:Region[];region_count:number;foreground_pixels:number;image_size:number[];mask_size:number[];model_mask_size:number[];threshold:number;threshold_source:string;resized_input:boolean;coordinate_convention:string};
export type Cam={target_score:number;target_class:string;target_layer:string;heatmap:string;cam_overlay:string;note:string};
export type ClassCam=Classification & Cam;
export type SegCam=Segmentation & Cam & {selected_pixels:number;used_fallback:boolean};
export async function call<T>(path:string,file?:File,target?:string):Promise<T>{
  const form=new FormData(); if(file)form.append('file',file); if(target)form.append('target_class',target);
  const response=await fetch('/api'+path,file?{method:'POST',body:form,cache:'no-store'}:{cache:'no-store'});
  if(!response.ok){const data=await response.json().catch(()=>({})); throw new Error(typeof data.detail==='string'?data.detail:'Request failed ('+response.status+').');}
  return response.json();
}
